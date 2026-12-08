import asyncio
import hashlib
import json
import os
import re
import time
from typing import Literal

import requests
from dotenv import load_dotenv
from openai import OpenAI
from ragas import SingleTurnSample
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
    REPORTS_DIR,
    RETRIEVER_GOLDENS_FILE
)
from rag_app.rag.pipeline import (
    retrieve_and_compress,
    run_rag,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv(ENV_FILE, override=True)

# OLLAMA_MODEL = "llama3.2:latest"
OLLAMA_MODEL = "qwen2.5:3b"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# "compression" -> Eval point 1 only (post-compression retrieval metrics)
# "both"        -> Eval point 1 + Eval point 2 (adds Faithfulness & ResponseRelevancy)
EVAL_STAGE: Literal["compression", "both"] = "compression"

GOLDENS_FILE = RETRIEVER_GOLDENS_FILE

REPORT_FILE = REPORTS_DIR / "ollama_rag_results.json"
CHECKPOINT_FILE = REPORTS_DIR / "ollama_rag_checkpoint.json"

THRESHOLD = 0.7
TEST_GOLDENS = 5  # Set to None to run all goldens

# CPU-safe Ollama settings for 16 GB RAM
NUM_CTX = 8192
REQUEST_TIMEOUT = 300  # seconds per judge call
KEEP_ALIVE = "15m"
RETRY_ATTEMPTS = 3


# --------------------------------------------------
# OLLAMA PRE-FLIGHT CHECK & EVALUATORS
# --------------------------------------------------

def verify_ollama_ready(base_url: str, model_name: str) -> None:
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=5)
        resp.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"Cannot connect to Ollama at {base_url}. "
            f"Start Ollama first (`ollama serve`). Error: {error}"
        ) from error

    installed = {m["name"] for m in resp.json().get("models", [])}
    candidates = {model_name, f"{model_name}:latest"}
    if not (installed & candidates):
        raise RuntimeError(
            f"Model '{model_name}' not found in Ollama. "
            f"Run: ollama pull {model_name}\n"
            f"Installed models: {sorted(installed)}"
        )


def build_evaluators():
    client = OpenAI(
        base_url=f"{OLLAMA_BASE_URL.rstrip('/')}/v1",
        api_key="ollama",
        timeout=REQUEST_TIMEOUT,
    )
    judge_llm = llm_factory(
        OLLAMA_MODEL,
        provider="openai",
        client=client,
        temperature=0,
    )
    judge_embeddings = HuggingFaceEmbeddings(model=EMBEDDING_MODEL)
    return judge_llm, judge_embeddings


# --------------------------------------------------
# CHECKPOINT
# --------------------------------------------------

def load_checkpoint() -> dict:
    if not CHECKPOINT_FILE.exists():
        return {"completed_metrics": {}}

    try:
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        print("Invalid checkpoint. Starting a fresh checkpoint.")
        return {"completed_metrics": {}}


def save_checkpoint(checkpoint: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = CHECKPOINT_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(checkpoint, file, indent=4, ensure_ascii=False)
    os.replace(temp_file, CHECKPOINT_FILE)


def make_cache_key(
    query: str,
    expected_output: str,
    context: list[str],
    metric_name: str,
    actual_output: str = "",
) -> str:
    content = {
        "query": query,
        "expected_output": expected_output,
        "context": context,
        "actual_output": actual_output,
        "metric": metric_name,
        "model": OLLAMA_MODEL,
        "threshold": THRESHOLD,
    }
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_result(cache_key: str):
    return load_checkpoint()["completed_metrics"].get(cache_key)


def store_metric_result(cache_key: str, result: dict) -> None:
    checkpoint = load_checkpoint()
    checkpoint["completed_metrics"][cache_key] = result
    save_checkpoint(checkpoint)


# --------------------------------------------------
# LOAD GOLDENS & METRICS
# --------------------------------------------------

def load_goldens() -> list[dict]:
    with open(GOLDENS_FILE, "r", encoding="utf-8") as file:
        goldens = json.load(file)

    for index, golden in enumerate(goldens):
        if "input" not in golden or "expected_output" not in golden:
            raise ValueError(f"Invalid golden record at index {index}")

    return goldens[:TEST_GOLDENS] if TEST_GOLDENS is not None else goldens


def strip_sources_footer(answer: str) -> str:
    return re.split(r"\n+Sources:\n", answer, maxsplit=1)[0].strip()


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


# --------------------------------------------------
# EVALUATE ONE GOLDEN
# --------------------------------------------------

def score_with_retry(metric, sample: SingleTurnSample) -> float:
    for attempt in range(RETRY_ATTEMPTS):
        try:
            score = asyncio.run(metric.single_turn_ascore(sample))
            return float(score)
        except Exception as error:
            if attempt == RETRY_ATTEMPTS - 1:
                raise
            print(f"Ollama call failed ({error}). Retrying...")
            time.sleep(2)


def run_metric_group(
    index: int,
    metrics: list,
    sample: SingleTurnSample,
    query: str,
    expected_output: str,
    retrieval_context: list[str],
    cache_actual_output: str,
    target_dict: dict,
) -> None:
    for metric in metrics:
        name = metric.__class__.__name__
        cache_key = make_cache_key(
            query=query,
            expected_output=expected_output,
            context=retrieval_context,
            metric_name=name,
            actual_output=cache_actual_output,
        )

        cached = get_cached_result(cache_key)
        if cached is not None:
            target_dict[name] = cached
            print(f"Golden {index + 1} | {name}: Loaded from checkpoint")
            continue

        start = time.monotonic()
        try:
            raw_score = score_with_retry(metric, sample)
            metric_result = {
                "score": round(raw_score, 4),
                "passed": raw_score >= THRESHOLD,
            }
            target_dict[name] = metric_result
            store_metric_result(cache_key, metric_result)
            elapsed = time.monotonic() - start
            print(f"Golden {index + 1} | {name}: {metric_result['score']} ({elapsed:.1f}s)")
        except Exception as error:
            target_dict[name] = {
                "score": None,
                "passed": None,
                "error": str(error),
            }
            print(f"Golden {index + 1} | {name} failed: {error}")


def evaluate_one(
    index: int,
    golden: dict,
    compression_metrics: list,
    generation_metrics: list,
) -> dict:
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

        sample = SingleTurnSample(
            user_input=query,
            response=eval_answer,
            reference=expected_output,
            retrieved_contexts=compressed_context,
        )

        result = {
            "input": query,
            "strategy": pipeline_out["strategy"],
            "reranked_count": len(pipeline_out["reranked_documents"]),
            "compressed_count": len(compressed_context),
            "sources": pipeline_out["sources"],
            "metrics": {},
        }

        if EVAL_STAGE == "both":
            result["actual_output"] = raw_answer

        # Eval Checkpoint 1: Post-Compression
        run_metric_group(
            index=index,
            metrics=compression_metrics,
            sample=sample,
            query=query,
            expected_output=expected_output,
            retrieval_context=compressed_context,
            cache_actual_output="",
            target_dict=result["metrics"],
        )

        # Eval Checkpoint 2: Post-Generation
        if generation_metrics:
            run_metric_group(
                index=index,
                metrics=generation_metrics,
                sample=sample,
                query=query,
                expected_output=expected_output,
                retrieval_context=compressed_context,
                cache_actual_output=eval_answer or "",
                target_dict=result["metrics"],
            )

        return result

    except Exception as error:
        print(f"Golden {index + 1} failed: {error}")
        return {
            "input": query,
            "error": str(error),
            "metrics": {},
        }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate_rag() -> None:
    verify_ollama_ready(OLLAMA_BASE_URL, OLLAMA_MODEL)

    goldens = load_goldens()
    if not goldens:
        raise ValueError("Golden dataset is empty.")

    judge_llm, judge_embeddings = build_evaluators()
    compression_metrics, generation_metrics = create_metrics(
        judge_llm, judge_embeddings
    )

    metric_names = [m.__class__.__name__ for m in compression_metrics] + [
        m.__class__.__name__ for m in generation_metrics
    ]

    print("\n========== OLLAMA RAGAS RAG EVALUATION ==========")
    print(f"Judge: {OLLAMA_MODEL} ({OLLAMA_BASE_URL})")
    print(f"Stage: {EVAL_STAGE} | Threshold: {THRESHOLD}")
    print(f"Goldens: {len(goldens)} | Metrics per golden: {len(metric_names)}")

    start_total = time.monotonic()

    # Strictly sequential loop: parallel workers cause CPU thrashing on local Ollama
    results = [
        evaluate_one(index, golden, compression_metrics, generation_metrics)
        for index, golden in enumerate(goldens)
    ]

    summary = {}
    for name in metric_names:
        scores = [
            r["metrics"][name]["score"]
            for r in results
            if r and name in r.get("metrics", {}) and r["metrics"][name].get("score") is not None
        ]
        passed = [
            r["metrics"][name]["passed"]
            for r in results
            if r and name in r.get("metrics", {}) and r["metrics"][name].get("passed") is not None
        ]
        summary[name] = {
            "mean_score": round(sum(scores) / len(scores), 4) if scores else None,
            "passed": sum(passed),
            "evaluated": len(scores),
            "failed": len(results) - len(scores),
        }

    output = {
        "judge_model": OLLAMA_MODEL,
        "eval_stage": EVAL_STAGE,
        "threshold": THRESHOLD,
        "total_goldens": len(goldens),
        "elapsed_seconds": round(time.monotonic() - start_total, 2),
        "summary": summary,
        "results": results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUATION SUMMARY ==========")
    for name, values in summary.items():
        print(
            f"{name}: mean={values['mean_score']} | "
            f"passed={values['passed']}/{values['evaluated']} | failed={values['failed']}"
        )

    print(f"\nTotal time: {output['elapsed_seconds']}s")
    print(f"Report saved: {REPORT_FILE}")
    print(f"Checkpoint saved: {CHECKPOINT_FILE}")


if __name__ == "__main__":
    evaluate_rag()