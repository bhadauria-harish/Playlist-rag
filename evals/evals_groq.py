import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    ContextRelevance,
    Faithfulness,
)

from rag_app.core.config import (
    EMBEDDING_MODEL,
    ENV_FILE,
    GOLDENS_DIR,
    JUDGE_MODEL,
    REPORTS_DIR,
    RETRIEVER_GOLDENS_FILE
)
from rag_app.rag.pipeline import (
    retrieve_and_compress,
    run_rag,
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv(ENV_FILE, override=True)

# "compression" -> Eval point 1 only (post-compression retrieval metrics)
# "both"        -> Eval point 1 + Eval point 2 (adds Faithfulness & AnswerRelevancy)
EVAL_STAGE: Literal["compression", "both"] = "compression"

GOLDENS_FILE = RETRIEVER_GOLDENS_FILE

REPORT_FILE = REPORTS_DIR / "groq_rag_results.json"
CHECKPOINT_FILE = REPORTS_DIR / "groq_rag_checkpoint.json"

THRESHOLD = 0.7
TEST_GOLDENS = 5  # Set to None to run all goldens

MAX_WORKERS = 1
RETRY_ATTEMPTS = 3

# Re-entrant lock prevents deadlock between store_metric_result and save_checkpoint
checkpoint_lock = threading.RLock()


# --------------------------------------------------
# GROQ JUDGE & EMBEDDINGS
# --------------------------------------------------

def build_evaluators():
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError("GROQ_API_KEY not found in .env")

    client = AsyncOpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        timeout=120,
        max_retries=0,
    )

    judge_llm = llm_factory(
        JUDGE_MODEL,
        provider="openai",
        client=client,
        temperature=0,
        max_tokens=4096,
    )

    judge_embeddings = (
        HuggingFaceEmbeddings(model=EMBEDDING_MODEL)
        if EVAL_STAGE == "both"
        else None
    )

    return client, judge_llm, judge_embeddings


# --------------------------------------------------
# CHECKPOINT MANAGEMENT
# --------------------------------------------------

def load_checkpoint() -> dict:
    if not CHECKPOINT_FILE.exists():
        return {
            "judge_model": JUDGE_MODEL,
            "threshold": THRESHOLD,
            "completed_metrics": {},
        }

    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
        checkpoint = json.load(file)

    if "completed_metrics" not in checkpoint:
        checkpoint["completed_metrics"] = {}

    return checkpoint


def save_checkpoint(checkpoint: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = CHECKPOINT_FILE.with_suffix(".tmp")

    with checkpoint_lock:
        with open(temp_file, "w", encoding="utf-8") as file:
            json.dump(
                checkpoint,
                file,
                indent=4,
                ensure_ascii=False,
            )

        # Atomic replacement prevents partially written JSON.
        os.replace(temp_file, CHECKPOINT_FILE)


def create_cache_key(
    query: str,
    expected_output: str,
    retrieval_context: list[str],
    metric_name: str,
    actual_output: str = "",
) -> str:
    cache_data = {
        "query": query,
        "expected_output": expected_output,
        "retrieval_context": retrieval_context,
        "actual_output": actual_output,
        "metric": metric_name,
        "judge_model": JUDGE_MODEL,
        "threshold": THRESHOLD,
    }

    serialized = json.dumps(
        cache_data,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def get_cached_result(cache_key: str):
    with checkpoint_lock:
        checkpoint = load_checkpoint()
        return checkpoint["completed_metrics"].get(cache_key)


def store_metric_result(cache_key: str, metric_result: dict) -> None:
    with checkpoint_lock:
        checkpoint = load_checkpoint()
        checkpoint["completed_metrics"][cache_key] = metric_result
        save_checkpoint(checkpoint)


# --------------------------------------------------
# LOAD GOLDENS
# --------------------------------------------------

def load_goldens() -> list[dict]:
    with open(GOLDENS_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        goldens = next((v for v in data.values() if isinstance(v, list)), [])
    else:
        goldens = data

    normalized = []
    for index, golden in enumerate(goldens):
        if not isinstance(golden, dict):
            raise ValueError(f"Invalid golden record at index {index}")

        query = (
            golden.get("input")
            or golden.get("question")
            or golden.get("user_input")
        )
        expected = (
            golden.get("expected_output")
            or golden.get("ground_truth")
            or golden.get("reference")
            or golden.get("answer")
        )
        if not query or not expected:
            raise ValueError(f"Invalid golden record at index {index}")

        normalized.append({"input": query, "expected_output": expected})

    return normalized[:TEST_GOLDENS] if TEST_GOLDENS is not None else normalized


def strip_sources_footer(answer: str) -> str:
    return re.split(r"\n+Sources:\n", answer, maxsplit=1)[0].strip()


# --------------------------------------------------
# METRICS & SCORING
# --------------------------------------------------

def get_metric_names() -> list[str]:
    names = [
        "ContextRecall",
        "ContextPrecisionWithReference",
        "ContextRelevance",
    ]
    if EVAL_STAGE == "both":
        names.extend(["Faithfulness", "AnswerRelevancy"])
    return names


def create_metrics(judge_llm, judge_embeddings):
    compression_metrics = [
        ContextRecall(llm=judge_llm),
        ContextPrecisionWithReference(llm=judge_llm),
        ContextRelevance(llm=judge_llm),
    ]

    generation_metrics = (
        [
            Faithfulness(llm=judge_llm),
            AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ]
        if EVAL_STAGE == "both"
        else []
    )

    return compression_metrics, generation_metrics


async def score_with_retry(metric, sample_data: dict) -> float:
    accepted_params = inspect.signature(metric.ascore).parameters
    kwargs = {
        key: value
        for key, value in sample_data.items()
        if key in accepted_params and value is not None
    }

    for attempt in range(RETRY_ATTEMPTS):
        try:
            result = await metric.ascore(**kwargs)
            raw = result.value if hasattr(result, "value") else result
            return float(raw)
        except Exception as error:
            if attempt == RETRY_ATTEMPTS - 1:
                raise

            wait_time = 2 ** (attempt + 1)
            print(
                f"Groq judge request failed: {error}. "
                f"Retrying in {wait_time}s..."
            )
            await asyncio.sleep(wait_time)


async def run_metric_group(
    index: int,
    metrics: list,
    sample_data: dict,
    query: str,
    expected_output: str,
    retrieval_context: list[str],
    cache_actual_output: str,
    target_dict: dict,
) -> None:
    for metric in metrics:
        metric_name = metric.__class__.__name__

        cache_key = create_cache_key(
            query=query,
            expected_output=expected_output,
            retrieval_context=retrieval_context,
            metric_name=metric_name,
            actual_output=cache_actual_output,
        )

        cached_result = get_cached_result(cache_key)

        if cached_result is not None:
            target_dict[metric_name] = cached_result
            print(
                f"Golden {index + 1} | {metric_name}: "
                f"SKIPPED (cached)"
            )
            continue

        try:
            raw_score = await score_with_retry(metric, sample_data)

            metric_result = {
                "score": round(raw_score, 4),
                "passed": raw_score >= THRESHOLD,
            }

            store_metric_result(cache_key, metric_result)
            target_dict[metric_name] = metric_result

            print(
                f"Golden {index + 1} | {metric_name}: "
                f"{metric_result['score']} | SAVED"
            )

        except Exception as error:
            target_dict[metric_name] = {
                "score": None,
                "passed": None,
                "error": str(error),
            }

            print(
                f"Golden {index + 1} | "
                f"{metric_name} failed: {error}"
            )


async def score_golden_async(
    index: int,
    sample_data: dict,
    query: str,
    expected_output: str,
    compressed_context: list[str],
    eval_answer: str | None,
    target_dict: dict,
) -> None:
    client, judge_llm, judge_embeddings = build_evaluators()
    try:
        compression_metrics, generation_metrics = create_metrics(
            judge_llm, judge_embeddings
        )

        # Eval Checkpoint 1: Post-Compression
        await run_metric_group(
            index=index,
            metrics=compression_metrics,
            sample_data=sample_data,
            query=query,
            expected_output=expected_output,
            retrieval_context=compressed_context,
            cache_actual_output="",
            target_dict=target_dict,
        )

        # Eval Checkpoint 2: Post-Generation
        if generation_metrics:
            await run_metric_group(
                index=index,
                metrics=generation_metrics,
                sample_data=sample_data,
                query=query,
                expected_output=expected_output,
                retrieval_context=compressed_context,
                cache_actual_output=eval_answer or "",
                target_dict=target_dict,
            )
    finally:
        await client.close()


# --------------------------------------------------
# PROCESS ONE GOLDEN RECORD
# --------------------------------------------------

def evaluate_one(index: int, golden: dict):
    query = golden["input"]
    expected_output = golden["expected_output"]

    print(f"\nProcessing golden {index + 1}: {query}")

    try:
        pipeline_out = (
            run_rag(query)
            if EVAL_STAGE == "both"
            else retrieve_and_compress(query)
        )

        compressed_context = [
            doc.page_content for doc in pipeline_out["compressed_documents"]
        ]
        raw_answer = pipeline_out.get("answer", "")
        eval_answer = (
            strip_sources_footer(raw_answer)
            if EVAL_STAGE == "both"
            else None
        )

        sample_data = {
            "user_input": query,
            "response": eval_answer,
            "reference": expected_output,
            "retrieved_contexts": compressed_context,
        }

        result = {
            "input": query,
            "expected_output": expected_output,
            "strategy": pipeline_out["strategy"],
            "reranked_count": len(pipeline_out["reranked_documents"]),
            "compressed_count": len(compressed_context),
            "sources": pipeline_out["sources"],
            "metrics": {},
        }

        if EVAL_STAGE == "both":
            result["actual_output"] = raw_answer

        asyncio.run(
            score_golden_async(
                index=index,
                sample_data=sample_data,
                query=query,
                expected_output=expected_output,
                compressed_context=compressed_context,
                eval_answer=eval_answer,
                target_dict=result["metrics"],
            )
        )

        return index, result

    except Exception as error:
        print(f"Golden {index + 1} failed: {error}")

        return index, {
            "input": query,
            "expected_output": expected_output,
            "error": str(error),
            "metrics": {},
        }


# --------------------------------------------------
# GENERATE FINAL REPORT
# --------------------------------------------------

def generate_report(results: list, total_goldens: int) -> None:
    metric_names = get_metric_names()

    summary = {}

    for name in metric_names:
        scores = [
            result["metrics"][name]["score"]
            for result in results
            if (
                result
                and name in result.get("metrics", {})
                and result["metrics"][name].get("score") is not None
            )
        ]

        passed = [
            result["metrics"][name]["passed"]
            for result in results
            if (
                result
                and name in result.get("metrics", {})
                and result["metrics"][name].get("passed") is not None
            )
        ]

        failed = sum(
            1
            for result in results
            if (
                not result
                or name not in result.get("metrics", {})
                or result["metrics"][name].get("score") is None
            )
        )

        summary[name] = {
            "mean_score": (
                round(sum(scores) / len(scores), 4)
                if scores else None
            ),
            "passed": sum(passed),
            "evaluated": len(scores),
            "failed": failed,
        }

    output = {
        "judge_model": JUDGE_MODEL,
        "eval_stage": EVAL_STAGE,
        "test_goldens": TEST_GOLDENS,
        "threshold": THRESHOLD,
        "max_workers": MAX_WORKERS,
        "total_goldens": total_goldens,
        "summary": summary,
        "results": results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n========== EVALUATION SUMMARY ==========")

    for name, values in summary.items():
        print(f"\n{name}")
        print(f"Mean score: {values['mean_score']}")
        print(f"Passed: {values['passed']}")
        print(f"Evaluated: {values['evaluated']}")
        print(f"Failed: {values['failed']}")

    print(f"\nReport saved: {REPORT_FILE}")


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate_retriever() -> None:
    goldens = load_goldens()
    metric_names = get_metric_names()

    # Load previous successful metric results.
    checkpoint = load_checkpoint()

    print("\n========== GROQ RAGAS EVALUATION ==========")
    print(f"Goldens file: {GOLDENS_FILE}")
    print(f"Total goldens: {len(goldens)} (TEST_GOLDENS={TEST_GOLDENS})")
    print(f"Stage: {EVAL_STAGE} | Threshold: {THRESHOLD}")
    print(f"Judge: {JUDGE_MODEL}")
    print(f"Concurrent workers: {MAX_WORKERS}")
    print(
        "Previously saved metric results:",
        len(checkpoint["completed_metrics"]),
    )

    results = [None] * len(goldens)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(evaluate_one, index, golden): index
            for index, golden in enumerate(goldens)
        }

        for future in as_completed(futures):
            index, result = future.result()
            results[index] = result

    # Generate the complete report using both cached
    # and newly evaluated metric results.
    generate_report(results, len(goldens))

    # Count successful and incomplete metrics.
    total_metrics = len(goldens) * len(metric_names)

    successful_metrics = sum(
        1
        for result in results
        if result
        for metric_result in result.get("metrics", {}).values()
        if metric_result.get("score") is not None
    )

    print("\n========== PROGRESS ==========")
    print(
        f"Successful metric evaluations: "
        f"{successful_metrics}/{total_metrics}"
    )
    print(
        f"Remaining metric evaluations: "
        f"{total_metrics - successful_metrics}"
    )

    if successful_metrics == total_metrics:
        print("\nAll evaluation metrics completed successfully!")
    else:
        print(
            "\nSome metrics are incomplete. "
            "Run the script again to retry them."
        )

    print(f"\nCheckpoint: {CHECKPOINT_FILE}")


if __name__ == "__main__":
    evaluate_retriever()