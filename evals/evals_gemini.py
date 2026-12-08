
import os
import re
import json
import time
import hashlib
import threading
import asyncio

from pathlib import Path
from typing import Optional, Type
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from pydantic import BaseModel
from google import genai
from google.genai import types

from langchain_groq import ChatGroq
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    ContextRelevance,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

from rag_app.core.config import (
    ENV_FILE,
    JUDGE_MODEL,
    REPORTS_DIR,
    RETRIEVER_GOLDENS_FILE,
)
from rag_app.rag.reranker import rerank_documents
from rag_app.rag.retriever import retrieve_with_strategy
from rag_app.rag.router import select_strategy


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv(ENV_FILE, override=True)

JUDGE_MODEL = "gemini-3.1-flash-lite"

GOLDENS_FILE = (
    Path(__file__).resolve().parents[1]
    / "goldens"
    / "retriever_goldens_campusX.json"
)

REPORT_FILE = REPORTS_DIR / "re-reranker_results.json"
CHECKPOINT_FILE = REPORTS_DIR / "re-ranker_eval_checkpoint.json"

THRESHOLD = 0.7

# Initial free-tier test: only 5 questions.
TEST_GOLDENS = 5

MAX_WORKERS = 2
RETRY_ATTEMPTS = 2

MIN_REQUEST_INTERVAL = 4.2

request_lock = threading.Lock()
checkpoint_lock = threading.RLock()

last_request_time = 0.0


# --------------------------------------------------
# GEMINI RATE LIMITER
# --------------------------------------------------

def wait_for_rate_limit():
    global last_request_time

    with request_lock:
        now = time.monotonic()

        wait_time = (
            MIN_REQUEST_INTERVAL
            - (now - last_request_time)
        )

        if wait_time > 0:
            time.sleep(wait_time)

        last_request_time = time.monotonic()


# --------------------------------------------------
# GEMINI JUDGE
# --------------------------------------------------

class GeminiJudge(DeepEvalBaseLLM):

    def __init__(self):
        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found in .env"
            )

        self.client = genai.Client(api_key=api_key)

    def load_model(self):
        return self.client

    def get_model_name(self):
        return JUDGE_MODEL

    def generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ):

        for attempt in range(RETRY_ATTEMPTS):

            try:
                wait_for_rate_limit()

                config = types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=4096,
                )

                if schema is not None:
                    config.response_mime_type = "application/json"
                    config.response_schema = schema

                response = self.client.models.generate_content(
                    model=JUDGE_MODEL,
                    contents=prompt,
                    config=config,
                )

                if not response.text:
                    raise ValueError(
                        "Empty response from Gemini."
                    )

                if schema is None:
                    return response.text

                if response.parsed is not None:
                    if isinstance(response.parsed, schema):
                        return response.parsed

                    return schema.model_validate(
                        response.parsed
                    )

                match = re.search(
                    r"\{.*\}",
                    response.text,
                    re.DOTALL,
                )

                if not match:
                    raise ValueError(
                        "Gemini did not return valid JSON."
                    )

                return schema.model_validate_json(
                    match.group()
                )

            except Exception as error:

                if attempt == RETRY_ATTEMPTS - 1:
                    raise

                wait_time = 2 ** (attempt + 2)

                print(
                    f"Gemini request failed: {error}. "
                    f"Retrying in {wait_time}s..."
                )

                time.sleep(wait_time)

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
    ):
        return await asyncio.to_thread(
            self.generate,
            prompt,
            schema,
        )


# --------------------------------------------------
# CHECKPOINT
# --------------------------------------------------

def load_checkpoint():

    if not CHECKPOINT_FILE.exists():
        return {"completed_metrics": {}}

    try:
        with open(
            CHECKPOINT_FILE,
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        print("Invalid checkpoint. Starting a fresh checkpoint.")
        return {"completed_metrics": {}}


def save_checkpoint(checkpoint):

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    temp_file = CHECKPOINT_FILE.with_suffix(".tmp")

    with checkpoint_lock:
        with open(
            temp_file,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                checkpoint,
                file,
                indent=4,
                ensure_ascii=False,
            )

        os.replace(temp_file, CHECKPOINT_FILE)


def make_cache_key(query, expected_output, context, metric_name):

    content = {
        "query": query,
        "expected_output": expected_output,
        "context": context,
        "metric": metric_name,
        "model": JUDGE_MODEL,
        "threshold": THRESHOLD,
    }

    raw = json.dumps(
        content,
        sort_keys=True,
        ensure_ascii=False,
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


def get_cached_result(cache_key):

    with checkpoint_lock:
        checkpoint = load_checkpoint()

        return checkpoint["completed_metrics"].get(
            cache_key
        )


def store_metric_result(cache_key, result):

    with checkpoint_lock:
        checkpoint = load_checkpoint()

        checkpoint["completed_metrics"][cache_key] = result

        save_checkpoint(checkpoint)


# --------------------------------------------------
# LOAD GOLDENS
# --------------------------------------------------

def load_goldens():

    with open(
        GOLDENS_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        goldens = json.load(file)

    for index, golden in enumerate(goldens):

        if (
            "input" not in golden
            or "expected_output" not in golden
        ):
            raise ValueError(
                f"Invalid golden record at index {index}"
            )

    if TEST_GOLDENS is not None:
        goldens = goldens[:TEST_GOLDENS]

    return goldens


# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

def retrieve_context(query):

    strategy = select_strategy(query)

    candidates = retrieve_with_strategy(
        query,
        strategy,
    )

    final_documents = rerank_documents(
        query,
        candidates,
    )

    return [
        document.page_content
        for document in final_documents
    ]


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def create_metrics(judge):

    return [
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


# --------------------------------------------------
# EVALUATE ONE GOLDEN
# --------------------------------------------------

def evaluate_one(index, golden):

    query = golden["input"]
    expected_output = golden["expected_output"]

    print(f"\nProcessing golden {index + 1}: {query}")

    try:
        retrieval_context = retrieve_context(query)

        test_case = LLMTestCase(
            input=query,
            actual_output="Retriever-only evaluation.",
            expected_output=expected_output,
            retrieval_context=retrieval_context,
        )

        judge = GeminiJudge()
        metrics = create_metrics(judge)

        result = {
            "input": query,
            "retrieved_context_count": len(retrieval_context),
            "metrics": {},
        }

        for metric in metrics:

            name = metric.__class__.__name__

            cache_key = make_cache_key(
                query,
                expected_output,
                retrieval_context,
                name,
            )

            cached = get_cached_result(cache_key)

            if cached is not None:
                result["metrics"][name] = cached

                print(
                    f"Golden {index + 1} | {name}: "
                    f"Loaded from checkpoint"
                )
                continue

            try:
                metric.measure(test_case)

                metric_result = {
                    "score": metric.score,
                    "passed": metric.score >= THRESHOLD,
                    "reason": metric.reason,
                }

                result["metrics"][name] = metric_result

                # Save every successful metric immediately.
                store_metric_result(
                    cache_key,
                    metric_result,
                )

                print(
                    f"Golden {index + 1} | {name}: "
                    f"{metric.score}"
                )

            except Exception as error:

                result["metrics"][name] = {
                    "score": None,
                    "passed": None,
                    "error": str(error),
                }

                print(
                    f"Golden {index + 1} | {name} failed: {error}"
                )

        return index, result

    except Exception as error:

        print(f"Golden {index + 1} failed: {error}")

        return index, {
            "input": query,
            "error": str(error),
            "metrics": {},
        }


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate_retriever():

    goldens = load_goldens()

    if not goldens:
        raise ValueError("Golden dataset is empty.")

    print("\n========== GEMINI RAG EVALUATION ==========")
    print(f"Judge: {JUDGE_MODEL}")
    print(f"Test goldens: {len(goldens)}")
    print(f"Metrics per golden: 3")
    print(f"Maximum workers: {MAX_WORKERS}")
    print(f"Request interval: {MIN_REQUEST_INTERVAL}s")

    results = [None] * len(goldens)

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {
            executor.submit(
                evaluate_one,
                index,
                golden,
            ): index
            for index, golden in enumerate(goldens)
        }

        for future in as_completed(futures):

            index, result = future.result()
            results[index] = result

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    metric_names = [
        "ContextualRecallMetric",
        "ContextualPrecisionMetric",
        "ContextualRelevancyMetric",
    ]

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

        summary[name] = {
            "mean_score": (
                round(sum(scores) / len(scores), 4)
                if scores else None
            ),
            "passed": sum(passed),
            "evaluated": len(scores),
            "failed": len(results) - len(scores),
        }

    output = {
        "judge_model": JUDGE_MODEL,
        "threshold": THRESHOLD,
        "max_workers": MAX_WORKERS,
        "total_goldens": len(goldens),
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
    print(f"Checkpoint saved: {CHECKPOINT_FILE}")


if __name__ == "__main__":
    evaluate_retriever()
