import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

try:
    from langsmith import traceable
except ImportError:
    def traceable(*args, **kwargs):
        def decorator(func):
            return func
        return decorator(args[0]) if args and callable(args[0]) else decorator

from rag_app.core.config import (
    ENV_FILE,
    GOLDENS_DIR,
    REPORTS_DIR,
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

JUDGE_MODEL = "gemini-3.5-flash-lite"

# "compression" -> Eval point 1 only (post-compression retrieval metrics)
# "both"        -> Eval point 1 + Eval point 2 (adds Faithfulness & AnswerRelevancy)
EVAL_STAGE: Literal["compression", "both"] = "compression"

GOLDENS_FILE = GOLDENS_DIR / "retriever_goldens_campusX.json"

REPORT_FILE = REPORTS_DIR / "single_judge_results.json"
CHECKPOINT_FILE = REPORTS_DIR / "single_judge_checkpoint.json"

THRESHOLD = 0.7
TEST_GOLDENS = None

MAX_WORKERS = 2
RETRY_ATTEMPTS = 2
MIN_REQUEST_INTERVAL = 4.2

request_lock = threading.Lock()
checkpoint_lock = threading.RLock()
last_request_time = 0.0


# --------------------------------------------------
# RESPONSE SCHEMAS
# --------------------------------------------------

class MetricScore(BaseModel):
    score: float = Field(description="Score between 0.0 and 1.0.")
    reason: str = Field(description="One concise sentence justifying the score.")


class CompressionEvalResponse(BaseModel):
    ContextualRecallMetric: MetricScore
    ContextualPrecisionMetric: MetricScore
    ContextualRelevancyMetric: MetricScore


class FullEvalResponse(CompressionEvalResponse):
    FaithfulnessMetric: MetricScore
    AnswerRelevancyMetric: MetricScore


# --------------------------------------------------
# GEMINI RATE LIMITER & CLIENT
# --------------------------------------------------

def wait_for_rate_limit() -> None:
    global last_request_time

    with request_lock:
        now = time.monotonic()
        wait_time = MIN_REQUEST_INTERVAL - (now - last_request_time)
        if wait_time > 0:
            time.sleep(wait_time)
        last_request_time = time.monotonic()


def build_judge_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env")
    return genai.Client(api_key=api_key)


def build_eval_prompt(
    query: str,
    expected_output: str,
    compressed_context: list[str],
    actual_output: str = "",
) -> str:
    formatted_context = "\n\n".join(
        f"[Chunk {idx}]\n{chunk}"
        for idx, chunk in enumerate(compressed_context, start=1)
    ) or "[No chunks retrieved]"

    rubric = [
        "- ContextualRecallMetric: Fraction of key facts in Expected Output that are supported by the Retrieved Context.",
        "- ContextualPrecisionMetric: Whether the most relevant chunks appear ranked at the top (lower Chunk numbers) before irrelevant ones.",
        "- ContextualRelevancyMetric: Fraction of statements in the Retrieved Context that are directly useful for answering the Query.",
    ]

    answer_block = ""
    if EVAL_STAGE == "both":
        rubric.extend([
            "- FaithfulnessMetric: Fraction of factual claims in Actual Output that are strictly supported by the Retrieved Context. Ignore inline video citation tags like [10].",
            "- AnswerRelevancyMetric: How directly and completely Actual Output answers the Query without off-topic filler.",
        ])
        answer_block = f"\n\nActual Output:\n{actual_output}"

    rubric_text = "\n".join(rubric)

    return f"""You are a strict RAG evaluator. Score each metric from 0.0 to 1.0 based strictly on the evidence below. Do not inflate scores—penalize missing facts, noisy chunks, or unsupported claims.

Metric Definitions:
{rubric_text}

Query:
{query}

Expected Output (Reference):
{expected_output}

Retrieved Context (Ordered by Rank):
{formatted_context}{answer_block}"""


@traceable(
    name="gemini_single_call_judge",
    run_type="llm",
    metadata={"judge_model": JUDGE_MODEL, "judge_mode": "single_structured_call"},
)
def judge_single_call(
    client: genai.Client,
    query: str,
    expected_output: str,
    compressed_context: list[str],
    actual_output: str = "",
) -> dict:
    schema = FullEvalResponse if EVAL_STAGE == "both" else CompressionEvalResponse
    prompt = build_eval_prompt(query, expected_output, compressed_context, actual_output)

    for attempt in range(RETRY_ATTEMPTS):
        try:
            wait_for_rate_limit()

            response = client.models.generate_content(
                model=JUDGE_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=2048,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )

            if not response.text:
                raise ValueError("Empty response from Gemini.")

            if response.parsed is not None:
                parsed = (
                    response.parsed
                    if isinstance(response.parsed, schema)
                    else schema.model_validate(response.parsed)
                )
            else:
                match = re.search(r"\{.*\}", response.text, re.DOTALL)
                if not match:
                    raise ValueError("Gemini did not return valid JSON.")
                parsed = schema.model_validate_json(match.group())

            metrics = {}
            for name, item in parsed.model_dump().items():
                score = round(max(0.0, min(1.0, float(item["score"]))), 4)
                metrics[name] = {
                    "score": score,
                    "passed": score >= THRESHOLD,
                    "reason": item["reason"].strip(),
                }
            return metrics

        except Exception as error:
            if attempt == RETRY_ATTEMPTS - 1:
                raise
            wait_time = 2 ** (attempt + 2)
            print(f"Gemini request failed: {error}. Retrying in {wait_time}s...")
            time.sleep(wait_time)


# --------------------------------------------------
# CHECKPOINT
# --------------------------------------------------

def load_checkpoint() -> dict:
    if not CHECKPOINT_FILE.exists():
        return {"completed": {}}

    try:
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as file:
            checkpoint = json.load(file)
        if "completed" not in checkpoint:
            checkpoint["completed"] = {}
        return checkpoint
    except (json.JSONDecodeError, OSError):
        print("Invalid checkpoint. Starting a fresh checkpoint.")
        return {"completed": {}}


def save_checkpoint(checkpoint: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = CHECKPOINT_FILE.with_suffix(".tmp")

    with checkpoint_lock:
        with open(temp_file, "w", encoding="utf-8") as file:
            json.dump(checkpoint, file, indent=4, ensure_ascii=False)
        os.replace(temp_file, CHECKPOINT_FILE)


def make_cache_key(
    query: str,
    expected_output: str,
    context: list[str],
    actual_output: str,
) -> str:
    content = {
        "query": query,
        "expected_output": expected_output,
        "context": context,
        "actual_output": actual_output,
        "eval_stage": EVAL_STAGE,
        "model": JUDGE_MODEL,
        "threshold": THRESHOLD,
    }
    raw = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached_result(cache_key: str):
    with checkpoint_lock:
        return load_checkpoint()["completed"].get(cache_key)


def store_result(cache_key: str, metrics: dict) -> None:
    with checkpoint_lock:
        checkpoint = load_checkpoint()
        checkpoint["completed"][cache_key] = metrics
        save_checkpoint(checkpoint)


# --------------------------------------------------
# HELPERS & EVALUATION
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


def get_metric_names() -> list[str]:
    names = [
        "ContextualRecallMetric",
        "ContextualPrecisionMetric",
        "ContextualRelevancyMetric",
    ]
    if EVAL_STAGE == "both":
        names.extend(["FaithfulnessMetric", "AnswerRelevancyMetric"])
    return names


@traceable(name="evaluate_golden_single_call", run_type="chain")
def evaluate_one(index: int, golden: dict, client: genai.Client):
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
        eval_answer = strip_sources_footer(raw_answer) if EVAL_STAGE == "both" else ""

        cache_key = make_cache_key(query, expected_output, compressed_context, eval_answer)
        metrics = get_cached_result(cache_key)

        if metrics is not None:
            print(f"Golden {index + 1}: Loaded all metrics from checkpoint")
        else:
            metrics = judge_single_call(
                client=client,
                query=query,
                expected_output=expected_output,
                compressed_context=compressed_context,
                actual_output=eval_answer,
            )
            store_result(cache_key, metrics)
            score_line = " | ".join(
                f"{k.replace('Metric', '')}: {v['score']}"
                for k, v in metrics.items()
            )
            print(f"Golden {index + 1} | {score_line}")

        result = {
            "input": query,
            "expected_output": expected_output,
            "strategy": pipeline_out["strategy"],
            "reranked_count": len(pipeline_out["reranked_documents"]),
            "compressed_count": len(compressed_context),
            "sources": pipeline_out["sources"],
            "metrics": metrics,
        }
        if EVAL_STAGE == "both":
            result["actual_output"] = raw_answer

        return index, result

    except Exception as error:
        print(f"Golden {index + 1} failed: {error}")
        return index, {
            "input": query,
            "expected_output": expected_output,
            "error": str(error),
            "metrics": {},
        }


@traceable(name="evaluate_rag_single_call", run_type="chain")
def evaluate_rag() -> None:
    goldens = load_goldens()
    if not goldens:
        raise ValueError("Golden dataset is empty.")

    metric_names = get_metric_names()
    checkpoint = load_checkpoint()

    print("\n========== SINGLE-CALL GEMINI RAG EVALUATION ==========")
    print(f"Goldens file: {GOLDENS_FILE}")
    print(f"Judge: {JUDGE_MODEL} | Stage: {EVAL_STAGE} | Threshold: {THRESHOLD}")
    print(f"Goldens: {len(goldens)} (TEST_GOLDENS={TEST_GOLDENS})")
    print(f"Concurrent workers: {MAX_WORKERS} | Total Gemini calls (max): {len(goldens)}")
    print(f"Previously saved golden evaluations: {len(checkpoint['completed'])}")

    start_total = time.monotonic()
    client = build_judge_client()
    results = [None] * len(goldens)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}
        for index, golden in enumerate(goldens):
            ctx = contextvars.copy_context()
            future = executor.submit(ctx.run, evaluate_one, index, golden, client)
            futures[future] = index

        for future in as_completed(futures):
            index, result = future.result()
            results[index] = result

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
        "judge_model": JUDGE_MODEL,
        "judge_mode": "single_structured_call",
        "eval_stage": EVAL_STAGE,
        "test_goldens": TEST_GOLDENS,
        "threshold": THRESHOLD,
        "max_workers": MAX_WORKERS,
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

    successful_goldens = sum(
        1 for r in results if r and len(r.get("metrics", {})) == len(metric_names)
    )
    print("\n========== PROGRESS ==========")
    print(f"Successful golden evaluations: {successful_goldens}/{len(goldens)}")
    print(f"Total time: {output['elapsed_seconds']}s")
    print(f"Report saved: {REPORT_FILE}")
    print(f"Checkpoint saved: {CHECKPOINT_FILE}")


if __name__ == "__main__":
    evaluate_rag()