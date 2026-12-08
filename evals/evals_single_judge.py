import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from rag_eval.config import ENV_FILE, REPORTS_DIR
from rag_eval.sources.rag_basic import (
    retrieve_and_compress,
    run_rag,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv(ENV_FILE, override=True)

JUDGE_MODEL = "gemini-3.1-flash-lite"
EVAL_STAGE: Literal["compression", "both"] = "both"

GOLDENS_FILE = (
    Path(__file__).resolve().parents[1]
    / "goldens"
    / "retriever_goldens.json"
)

REPORT_FILE = REPORTS_DIR / "single_judge_results.json"
CHECKPOINT_FILE = REPORTS_DIR / "single_judge_checkpoint.json"

THRESHOLD = 0.7
TEST_GOLDENS = 5  # Set to None to run all goldens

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

def wait_for_rate_limit():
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
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        print("Invalid checkpoint. Starting a fresh checkpoint.")
        return {"completed": {}}


def save_checkpoint(checkpoint: dict):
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


def store_result(cache_key: str, metrics: dict):
    with checkpoint_lock:
        checkpoint = load_checkpoint()
        checkpoint["completed"][cache_key] = metrics
        save_checkpoint(checkpoint)


# --------------------------------------------------
# HELPERS & EVALUATION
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
            "error": str(error),
            "metrics": {},
        }


def evaluate_rag():
    goldens = load_goldens()
    if not goldens:
        raise ValueError("Golden dataset is empty.")

    metric_names = [
        "ContextualRecallMetric",
        "ContextualPrecisionMetric",
        "ContextualRelevancyMetric",
    ]
    if EVAL_STAGE == "both":
        metric_names.extend(["FaithfulnessMetric", "AnswerRelevancyMetric"])

    print("\n========== SINGLE-CALL GEMINI RAG EVALUATION ==========")
    print(f"Judge: {JUDGE_MODEL} | Stage: {EVAL_STAGE} | Goldens: {len(goldens)}")
    print(f"Total Gemini judge calls (max): {len(goldens)}")

    client = build_judge_client()
    results = [None] * len(goldens)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(evaluate_one, index, golden, client): index
            for index, golden in enumerate(goldens)
        }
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
        "threshold": THRESHOLD,
        "total_goldens": len(goldens),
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

    print(f"\nReport saved: {REPORT_FILE}")


if __name__ == "__main__":
    evaluate_rag()