# Before and after compression recall ablation evaluation using OpenRouter judge model
import asyncio
from contextlib import nullcontext
import hashlib
import json
import logging
import os
import re
import time
from typing import Optional, Type
import uuid

from deepeval.metrics import ContextualRecallMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

try:
    from langsmith import traceable, tracing_context
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator(args[0]) if args and callable(args[0]) else decorator

    def tracing_context(*args, **kwargs):
        return nullcontext()

from rag_app.core.config import (
    ENV_FILE,
    JUDGE_MODEL as GROQ_COMPRESSION_MODEL,
    REPORTS_DIR,
    RETRIEVER_GOLDENS_FILE,
    TEST_GOLDENS
)
from rag_app.rag.pipeline import retrieve_and_compress

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv(ENV_FILE, override=True)

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

GOLDENS_FILE = RETRIEVER_GOLDENS_FILE

REPORT_FILE = REPORTS_DIR / "openrouter_recall_ablation_results.json"
CHECKPOINT_FILE = REPORTS_DIR / "openrouter_recall_ablation_checkpoint.json"

THRESHOLD = 0.7

REQUEST_TIMEOUT = 300  # seconds per judge call
RETRY_ATTEMPTS = 5


# --------------------------------------------------
# OPENROUTER DEEPEVAL JUDGE
# --------------------------------------------------

class OpenRouterJudge(DeepEvalBaseLLM):
    def __init__(self):
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError(
                "GROQ_API_KEY not found in environment or .env file (needed for compression)."
            )

        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY not found in environment or .env file (needed for eval)."
            )

        self.client = OpenAI(
            base_url=OPENROUTER_BASE_URL.rstrip("/"),
            api_key=api_key,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,
            default_headers={
                "HTTP-Referer": "https://github.com/bhadauria-harish/Playlist-rag",
                "X-Title": "Playlist-RAG Recall Ablation",
            },
        )

    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return OPENROUTER_MODEL

    @traceable(
        name="openrouter_deepeval_judge",
        run_type="llm",
        metadata={"judge_model": OPENROUTER_MODEL},
    )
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
                    model=OPENROUTER_MODEL,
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
                    raise ValueError("Empty response from OpenRouter judge.")

                cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

                if schema is None:
                    return cleaned

                match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                if not match:
                    raise ValueError("OpenRouter judge did not return a valid JSON object.")

                return schema.model_validate_json(match.group())

            except Exception as error:
                if attempt == RETRY_ATTEMPTS - 1:
                    raise

                wait_time = 2 ** (attempt + 1)
                print(f"OpenRouter call failed ({error}). Retrying in {wait_time}s...")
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
        "compression_model": GROQ_COMPRESSION_MODEL,
    }
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_metric_cache_key(
    query: str,
    expected_output: str,
    metric_label: str,
) -> str:
    content = {
        "query": query,
        "expected_output": expected_output,
        "metric": metric_label,
        "eval_model": OPENROUTER_MODEL,
        "compression_model": GROQ_COMPRESSION_MODEL,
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


def get_cached_metric(cache_key: str):
    return load_checkpoint()["completed_metrics"].get(cache_key)


def store_metric_result(cache_key: str, result: dict) -> None:
    checkpoint = load_checkpoint()
    checkpoint["completed_metrics"][cache_key] = result
    save_checkpoint(checkpoint)


# --------------------------------------------------
# LOAD GOLDENS
# --------------------------------------------------

def load_goldens() -> list[dict]:
    with open(GOLDENS_FILE, "r", encoding="utf-8") as file:
        goldens = json.load(file)

    if not isinstance(goldens, list):
        raise ValueError("Expected retriever_goldens.json to be a JSON list.")

    normalized = []
    for index, golden in enumerate(goldens):
        if not isinstance(golden, dict):
            raise ValueError(f"Invalid golden record at index {index}")

        query = golden.get("input")
        expected = golden.get("expected_output")
        if not query or not expected:
            raise ValueError(f"Invalid golden record at index {index}")

        normalized.append(
            {
                "id": golden.get("id", f"g{index + 1:03d}"),
                "input": query,
                "expected_output": expected,
                "source": golden.get("source"),
            }
        )

    return normalized[:TEST_GOLDENS] if TEST_GOLDENS is not None else normalized


# --------------------------------------------------
# EVALUATE RECALL (BEFORE VS AFTER COMPRESSION)
# --------------------------------------------------

def measure_recall_stage(
    golden_tag: str,
    label: str,
    judge: OpenRouterJudge,
    query: str,
    expected_output: str,
    retrieval_context: list[str],
) -> dict:
    cache_key = make_metric_cache_key(
        query=query,
        expected_output=expected_output,
        metric_label=label,
    )

    cached = get_cached_metric(cache_key)
    if cached is not None:
        print(f"[{golden_tag}] {label}: Loaded from checkpoint")
        return cached

    metric = ContextualRecallMetric(
        threshold=THRESHOLD,
        model=judge,
        include_reason=True,
    )
    test_case = LLMTestCase(
        input=query,
        actual_output="Retriever-only evaluation.",
        expected_output=expected_output,
        retrieval_context=retrieval_context,
    )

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
        store_metric_result(cache_key, metric_result)
        elapsed = time.monotonic() - start
        print(
            f"[{golden_tag}] {label}: {metric_result['score']} ({elapsed:.1f}s)"
            + (f" | Reason: {reason}" if reason else "")
        )
        return metric_result

    except Exception as error:
        print(f"[{golden_tag}] {label} failed: {error}")
        return {
            "score": None,
            "passed": None,
            "reason": None,
            "error": str(error),
        }


@traceable(name="evaluate_recall_ablation_golden", run_type="chain")
def evaluate_one(index: int, golden: dict, judge: OpenRouterJudge) -> dict:
    golden_tag = golden.get("id") or f"Golden {index + 1}"
    query = golden["input"]
    expected_output = golden["expected_output"]

    print(f"\nProcessing [{golden_tag}]: {query}")

    try:
        pipeline_key = make_pipeline_cache_key(query, expected_output)
        cached_pipeline = get_cached_pipeline(pipeline_key)

        if cached_pipeline is not None:
            before_context = cached_pipeline["before_compression_context"]
            after_context = cached_pipeline["after_compression_context"]
            print(f"[{golden_tag}] Groq retrieval & compression: Loaded from checkpoint")
        else:
            pipeline_out = retrieve_and_compress(query)
            before_context = [
                doc.page_content for doc in pipeline_out["reranked_documents"]
            ]
            after_context = [
                doc.page_content for doc in pipeline_out["compressed_documents"]
            ]
            store_pipeline_result(
                pipeline_key,
                {
                    "before_compression_context": before_context,
                    "after_compression_context": after_context,
                },
            )

        before_result = measure_recall_stage(
            golden_tag=golden_tag,
            label="ContextualRecallBeforeCompression",
            judge=judge,
            query=query,
            expected_output=expected_output,
            retrieval_context=before_context,
        )

        after_result = measure_recall_stage(
            golden_tag=golden_tag,
            label="ContextualRecallAfterCompression",
            judge=judge,
            query=query,
            expected_output=expected_output,
            retrieval_context=after_context,
        )

        return {
            "input": query,
            "metrics": {
                "ContextualRecallBeforeCompression": before_result,
                "ContextualRecallAfterCompression": after_result,
            },
        }

    except Exception as error:
        print(f"[{golden_tag}] failed: {error}")
        return {
            "input": query,
            "error": str(error),
            "metrics": {},
        }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

@traceable(name="evaluate_recall_compression_ablation", run_type="chain")
def evaluate_rag() -> None:
    judge = OpenRouterJudge()

    goldens = load_goldens()
    if not goldens:
        raise ValueError("Golden dataset is empty.")

    thread_id = os.getenv("LANGSMITH_THREAD_ID") or f"recall-ablation-{uuid.uuid4().hex[:8]}"
    checkpoint = load_checkpoint()

    metric_names = [
        "ContextualRecallBeforeCompression",
        "ContextualRecallAfterCompression",
    ]

    print("\n========== RECALL ABLATION: BEFORE VS AFTER COMPRESSION ==========")
    print(f"Compression Model (Groq): {GROQ_COMPRESSION_MODEL}")
    print(f"Eval Judge (OpenRouter): {OPENROUTER_MODEL} ({OPENROUTER_BASE_URL})")
    print(f"LangSmith Thread ID: {thread_id}")
    print(f"Goldens: {len(goldens)} | Threshold: {THRESHOLD}")
    print(
        f"Cached pipeline runs: {len(checkpoint['pipeline_outputs'])} | "
        f"Cached recall scores: {len(checkpoint['completed_metrics'])}"
    )

    start_total = time.monotonic()

    with tracing_context(metadata={"thread_id": thread_id}):
        results = [
            evaluate_one(index, golden, judge)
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

    before_mean = summary["ContextualRecallBeforeCompression"]["mean_score"]
    after_mean = summary["ContextualRecallAfterCompression"]["mean_score"]
    if before_mean is not None and after_mean is not None:
        summary["recall_delta_after_minus_before"] = round(after_mean - before_mean, 4)

    output = {
        "compression_model": GROQ_COMPRESSION_MODEL,
        "eval_judge_model": OPENROUTER_MODEL,
        "langsmith_thread_id": thread_id,
        "threshold": THRESHOLD,
        "total_goldens": len(goldens),
        "elapsed_seconds": round(time.monotonic() - start_total, 2),
        "summary": summary,
        "results": results,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n========== RECALL ABLATION SUMMARY ==========")
    for name in metric_names:
        values = summary[name]
        print(
            f"{name}: mean={values['mean_score']} | "
            f"passed={values['passed']}/{values['evaluated']} | failed={values['failed']}"
        )
    if "recall_delta_after_minus_before" in summary:
        print(f"Recall Delta (After - Before): {summary['recall_delta_after_minus_before']:+.4f}")

    print(f"\nTotal time: {output['elapsed_seconds']}s")
    print(f"Report saved: {REPORT_FILE}")
    print(f"Checkpoint saved: {CHECKPOINT_FILE}")


if __name__ == "__main__":
    evaluate_rag()