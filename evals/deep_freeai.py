import asyncio
import hashlib
import json
import logging
import os
import re
import time
from typing import Literal, Optional, Type

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from rag_app.core.config import (
    ENV_FILE,
    REPORTS_DIR,
    RETRIEVER_GOLDENS_FILE,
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

FREEAI_MODEL = "auto/coding:free"
FREEAI_BASE_URL = os.getenv("FREEAI_BASE_URL", "https://www.freeai.com/api/v1")

# "both"        -> Runs full RAG (generates LLM actual_output + evaluates all 5 metrics)
# "compression" -> Runs retrieval & compression only (evaluates the 3 retrieval metrics)
EVAL_STAGE: Literal["compression", "both"] = "compression"  # Change to "both" to run full RAG evaluation

GOLDENS_FILE = RETRIEVER_GOLDENS_FILE

REPORT_FILE = REPORTS_DIR / "freeai_deepeval_results.json"
CHECKPOINT_FILE = REPORTS_DIR / "freeai_deepeval_checkpoint.json"

THRESHOLD = 0.7
TEST_GOLDENS = None  # Set to None to run all goldens

REQUEST_TIMEOUT = 300  # seconds per judge call
RETRY_ATTEMPTS = 3


# --------------------------------------------------
# FREEAI DEEPEVAL JUDGE
# --------------------------------------------------

class FreeAIJudge(DeepEvalBaseLLM):
    def __init__(self):
        api_key = os.getenv("FREEAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "FREEAI_API_KEY not found in environment or .env file."
            )

        self.client = OpenAI(
            base_url=FREEAI_BASE_URL.rstrip("/"),
            api_key=api_key,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,
        )

    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return FREEAI_MODEL

    def generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ):
        if schema is not None:
            prompt += (
                "\n\nReturn only a valid JSON object matching "
                "this Pydantic schema (no markdown fences or extra text):\n"
                + json.dumps(schema.model_json_schema())
            )

        for attempt in range(RETRY_ATTEMPTS):
            try:
                response = self.client.chat.completions.create(
                    model=FREEAI_MODEL,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are a precise RAG evaluation judge. "
                                "Follow the evaluation instructions carefully."
                            ),
                        },
                        {
                            "role": "user",
                            "content": prompt,
                        },
                    ],
                    temperature=0,
                    max_tokens=4096,
                )

                content = response.choices[0].message.content
                if not content:
                    raise ValueError("Empty response from FreeAI judge.")

                # Strip reasoning tags or markdown fences if returned
                cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

                if schema is None:
                    return cleaned

                match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                if not match:
                    raise ValueError("FreeAI judge did not return a valid JSON object.")

                return schema.model_validate_json(match.group())

            except Exception as error:
                if attempt == RETRY_ATTEMPTS - 1:
                    raise

                wait_time = 2 ** (attempt + 1)
                print(f"FreeAI call failed ({error}). Retrying in {wait_time}s...")
                time.sleep(wait_time)

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ):
        return await asyncio.to_thread(self.generate, prompt, schema)


# --------------------------------------------------
# CHECKPOINT
# --------------------------------------------------

def load_checkpoint() -> dict:
    if not CHECKPOINT_FILE.exists():
        return {"pipeline_outputs": {}, "completed_metrics": {}}

    try:
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)
            data.setdefault("pipeline_outputs", {})
            data.setdefault("completed_metrics", {})
            return data
    except (json.JSONDecodeError, OSError):
        print("Invalid checkpoint. Starting a fresh checkpoint.")
        return {"pipeline_outputs": {}, "completed_metrics": {}}


def save_checkpoint(checkpoint: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = CHECKPOINT_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(checkpoint, file, indent=4, ensure_ascii=False)
    os.replace(temp_file, CHECKPOINT_FILE)


def make_pipeline_cache_key(query: str, expected_output: str) -> str:
    content = {
        "query": query,
        "expected_output": expected_output,
        "eval_stage": EVAL_STAGE,
    }
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_cache_key(
    query: str,
    expected_output: str,
    metric_name: str,
) -> str:
    content = {
        "query": query,
        "expected_output": expected_output,
        "eval_stage": EVAL_STAGE,
        "metric": metric_name,
        "model": FREEAI_MODEL,
        "threshold": THRESHOLD,
    }
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_pipeline(pipeline_key: str):
    return load_checkpoint()["pipeline_outputs"].get(pipeline_key)


def store_pipeline_result(pipeline_key: str, pipeline_data: dict) -> None:
    checkpoint = load_checkpoint()
    checkpoint["pipeline_outputs"][pipeline_key] = pipeline_data
    save_checkpoint(checkpoint)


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


def create_metrics(judge: FreeAIJudge):
    compression_metrics = [
        ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
        ),
        ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
        ),
        ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
        ),
    ]

    generation_metrics = (
        [
            FaithfulnessMetric(
                threshold=THRESHOLD,
                model=judge,
                include_reason=True,
            ),
            AnswerRelevancyMetric(
                threshold=THRESHOLD,
                model=judge,
                include_reason=True,
            ),
        ]
        if EVAL_STAGE == "both"
        else []
    )

    return compression_metrics, generation_metrics


# --------------------------------------------------
# EVALUATE ONE GOLDEN
# --------------------------------------------------

def run_metric_group(
    index: int,
    metrics: list,
    test_case: LLMTestCase,
    query: str,
    expected_output: str,
    target_dict: dict,
) -> None:
    for metric in metrics:
        name = metric.__class__.__name__
        cache_key = make_cache_key(
            query=query,
            expected_output=expected_output,
            metric_name=name,
        )

        cached = get_cached_result(cache_key)
        if cached is not None:
            target_dict[name] = cached
            print(f"Golden {index + 1} | {name}: Loaded from checkpoint")
            continue

        start = time.monotonic()
        try:
            metric.measure(test_case)
            if metric.score is None:
                raise ValueError("Metric returned None score.")

            raw_score = float(metric.score)
            reason = (getattr(metric, "reason", None) or "").strip() or None
            metric_result = {
                "score": round(raw_score, 4),
                "passed": raw_score >= THRESHOLD,
                "reason": reason,
            }
            target_dict[name] = metric_result
            store_metric_result(cache_key, metric_result)
            elapsed = time.monotonic() - start
            print(
                f"Golden {index + 1} | {name}: {metric_result['score']} ({elapsed:.1f}s)"
                + (f" | Reason: {reason}" if reason else "")
            )
        except Exception as error:
            target_dict[name] = {
                "score": None,
                "passed": None,
                "reason": None,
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
        pipeline_key = make_pipeline_cache_key(query, expected_output)
        cached_pipeline = get_cached_pipeline(pipeline_key)

        if cached_pipeline is not None:
            compressed_context = cached_pipeline["retrieved_context"]
            raw_answer = cached_pipeline.get("actual_output") or ""
            strategy = cached_pipeline["strategy"]
            reranked_count = cached_pipeline["reranked_count"]
            sources = cached_pipeline["sources"]
            print(f"Golden {index + 1} | RAG output: Loaded from checkpoint")
        else:
            pipeline_out = (
                run_rag(query)
                if EVAL_STAGE == "both"
                else retrieve_and_compress(query)
            )
            compressed_context = [
                doc.page_content for doc in pipeline_out["compressed_documents"]
            ]
            raw_answer = pipeline_out.get("answer", "")
            strategy = pipeline_out["strategy"]
            reranked_count = len(pipeline_out["reranked_documents"])
            sources = pipeline_out["sources"]

            store_pipeline_result(
                pipeline_key,
                {
                    "retrieved_context": compressed_context,
                    "actual_output": raw_answer if EVAL_STAGE == "both" else None,
                    "strategy": strategy,
                    "reranked_count": reranked_count,
                    "sources": sources,
                },
            )

        eval_answer = (
            strip_sources_footer(raw_answer)
            if EVAL_STAGE == "both"
            else "Retriever-only evaluation."
        )

        test_case = LLMTestCase(
            input=query,
            actual_output=eval_answer,
            expected_output=expected_output,
            retrieval_context=compressed_context,
        )

        result = {
            "input": query,
            "expected_output": expected_output,
            "actual_output": raw_answer if EVAL_STAGE == "both" else None,
            "retrieved_context": compressed_context,
            "strategy": strategy,
            "reranked_count": reranked_count,
            "compressed_count": len(compressed_context),
            "sources": sources,
            "metrics": {},
        }

        # Eval Checkpoint 1: Post-Compression
        run_metric_group(
            index=index,
            metrics=compression_metrics,
            test_case=test_case,
            query=query,
            expected_output=expected_output,
            target_dict=result["metrics"],
        )

        # Eval Checkpoint 2: Post-Generation
        if generation_metrics:
            run_metric_group(
                index=index,
                metrics=generation_metrics,
                test_case=test_case,
                query=query,
                expected_output=expected_output,
                target_dict=result["metrics"],
            )

        return result

    except Exception as error:
        print(f"Golden {index + 1} failed: {error}")
        return {
            "input": query,
            "expected_output": expected_output,
            "actual_output": None,
            "error": str(error),
            "metrics": {},
        }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate_rag() -> None:
    judge = FreeAIJudge()

    goldens = load_goldens()
    if not goldens:
        raise ValueError("Golden dataset is empty.")

    compression_metrics, generation_metrics = create_metrics(judge)

    metric_names = [m.__class__.__name__ for m in compression_metrics] + [
        m.__class__.__name__ for m in generation_metrics
    ]

    checkpoint = load_checkpoint()

    print("\n========== FREEAI DEEPEVAL RAG EVALUATION ==========")
    print(f"Judge: {FREEAI_MODEL} ({FREEAI_BASE_URL})")
    print(f"Stage: {EVAL_STAGE} | Threshold: {THRESHOLD}")
    print(f"Goldens: {len(goldens)} | Metrics per golden: {len(metric_names)}")
    print(
        f"Cached RAG outputs: {len(checkpoint['pipeline_outputs'])} | "
        f"Cached metric scores: {len(checkpoint['completed_metrics'])}"
    )

    start_total = time.monotonic()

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
        "judge_model": FREEAI_MODEL,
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