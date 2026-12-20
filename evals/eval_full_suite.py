"""4-layer DeepEval evaluation suite for Playlist-rag using an OpenRouter judge."""
# 4,6,11,14
import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Optional, Type
import uuid

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "evals" else SCRIPT_DIR
for path_str in (str(ROOT_DIR), str(SCRIPT_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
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

import rag_app.core.config as cfg
from rag_app.rag.generator import OUT_OF_SCOPE_RESPONSE, UNSAFE_RESPONSE
from rag_app.rag.pipeline import retrieve_and_compress, run_rag

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

load_dotenv(cfg.ENV_FILE, override=True)

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

LATEST_REPORT_FILE = cfg.REPORTS_DIR / "full_suite_evaluation.json"
THRESHOLD = 0.7
REQUEST_TIMEOUT = 180
RETRY_ATTEMPTS = 4

RETRIEVAL_LLM_METRICS = ("ContextualRecall", "ContextualPrecision", "ContextualRelevancy")
GENERATION_LLM_METRICS = ("Faithfulness", "AnswerRelevancy", "AnswerCorrectness")


# --------------------------------------------------
# 1. OPENROUTER DEEPEVAL JUDGE
# --------------------------------------------------

def _extract_json_for_schema(text: str, schema: Type[BaseModel]) -> BaseModel:
    """Extract and validate the first JSON object in text matching schema."""
    decoder = json.JSONDecoder()
    last_error: Exception | None = None

    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                return schema.model_validate(obj)
        except Exception as err:
            last_error = err

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return schema.model_validate_json(match.group())

    raise ValueError(f"OpenRouter judge did not return valid JSON ({last_error}).")


class OpenRouterJudge(DeepEvalBaseLLM):
    def __init__(
        self,
        model: str = OPENROUTER_MODEL,
        api_key: Optional[str] = None,
        base_url: str = OPENROUTER_BASE_URL,
        timeout: int = REQUEST_TIMEOUT,
        max_retries: int = RETRY_ATTEMPTS,
    ):
        resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not resolved_key:
            raise RuntimeError("OPENROUTER_API_KEY not found in environment or .env file.")

        self.model_name = model
        self.max_retries = max_retries
        self.client = OpenAI(
            base_url=base_url.rstrip("/"),
            api_key=resolved_key,
            timeout=timeout,
            max_retries=0,
        )

    def load_model(self):
        return self.client

    def get_model_name(self) -> str:
        return self.model_name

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

        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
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
                cleaned = re.sub(
                    r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE
                ).strip()

                if schema is None:
                    return cleaned

                return _extract_json_for_schema(cleaned, schema)

            except Exception as error:
                if attempt == self.max_retries - 1:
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
# 2. CONFIG FINGERPRINT & RESUMABLE REPORT STORAGE
# --------------------------------------------------

def _toggle_map() -> dict[str, bool]:
    return {
        "ROUTING": bool(cfg.ROUTING),
        "HYBRID_SEARCH": bool(cfg.HYBRID_SEARCH),
        "RERANKING": bool(cfg.RERANKING),
        "DEDUPLICATION": bool(cfg.DEDUPLICATION),
        "COMPRESSION": bool(cfg.COMPRESSION),
    }


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _prompts_hash() -> str:
    prompts_file = cfg.PACKAGE_DIR / "rag" / "prompts.py"
    return _file_hash(prompts_file) if prompts_file.exists() else "missing"


def _config_hash(toggles: dict[str, bool], golden_hash: str) -> str:
    payload = {
        **toggles,
        "DEFAULT_STRATEGY": cfg.DEFAULT_STRATEGY,
        "CANDIDATE_K": int(cfg.CANDIDATE_K),
        "FINAL_K": int(cfg.FINAL_K),
        "MAX_TOP_K": int(cfg.MAX_TOP_K),
        "RERANK_SCORE_THRESHOLD": float(cfg.RERANK_SCORE_THRESHOLD),
        "GRAY_ZONE_THRESHOLD": float(getattr(cfg, "GRAY_ZONE_THRESHOLD", 0.35)),
        "MIN_CHUNK_SCORE": float(getattr(cfg, "MIN_CHUNK_SCORE", 0.15)),
        "MIN_RELEVANCE_SCORE": float(getattr(cfg, "MIN_RELEVANCE_SCORE", 0.05)),
        "MIN_OVERLAP_CHARS": int(getattr(cfg, "MIN_OVERLAP_CHARS", 10)),
        "MAX_OVERLAP_CHARS": int(getattr(cfg, "MAX_OVERLAP_CHARS", 160)),
        "CHUNK_SIZE": int(cfg.CHUNK_SIZE),
        "CHUNK_OVERLAP": int(cfg.CHUNK_OVERLAP),
        "EMBEDDING_MODEL": cfg.EMBEDDING_MODEL,
        "MODEL": cfg.MODEL,
        "ROUTER_MODEL": cfg.ROUTER_MODEL,
        "RERANKER_MODEL": cfg.RERANKER_MODEL,
        "JUDGE": OPENROUTER_MODEL,
        "PROMPTS": _prompts_hash(),
        "GOLDENS": golden_hash,
        "MAX_RERANK_CANDIDATES": int(getattr(cfg, "MAX_RERANK_CANDIDATES", 20)),
        "RELATIVE_SCORE_RATIO": float(getattr(cfg, "RELATIVE_SCORE_RATIO", 0.40)),
        "MAX_CANDIDATES_PER_VIDEO": int(getattr(cfg, "MAX_CANDIDATES_PER_VIDEO", 5)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _filter_timings(raw_timings: dict[str, float], toggles: dict[str, bool]) -> dict[str, float]:
    allowed = {"retrieval", "generation", "total"}
    if toggles["ROUTING"]:
        allowed.add("routing")
    if toggles["RERANKING"]:
        allowed.add("rerank")
    if toggles["DEDUPLICATION"] or toggles["COMPRESSION"]:
        allowed.add("post_process")
    return {k: v for k, v in raw_timings.items() if k in allowed}


def load_or_init_report(
    report_path: Path,
    config_hash: str,
    active_toggles: list[str],
    golden_hash: str,
    fresh: bool = False,
) -> dict:
    if not fresh and report_path.exists():
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            if (
                data.get("config_hash") == config_hash
                and data.get("golden_dataset_hash") == golden_hash
                and isinstance(data.get("records"), list)
            ):
                return data
        except (json.JSONDecodeError, OSError):
            pass

    return {
        "config_hash": config_hash,
        "golden_dataset_hash": golden_hash,
        "active_toggles": active_toggles,
        "judge_model": OPENROUTER_MODEL,
        "threshold": THRESHOLD,
        "summary": {},
        "records": [],
    }


def save_report(report_path: Path, report_data: dict) -> None:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report_data, indent=2, ensure_ascii=False)
    for target in (report_path, LATEST_REPORT_FILE):
        tmp = target.with_suffix(".tmp")
        tmp.write_text(serialized, encoding="utf-8")
        os.replace(tmp, target)


# --------------------------------------------------
# 3. GOLDEN LOADER (STRATIFIED FOR LIMIT)
# --------------------------------------------------

def load_goldens(limit: int | None = None) -> list[dict]:
    if limit is None:
        limit = cfg.TEST_GOLDENS

    raw = json.loads(Path(cfg.RETRIEVER_GOLDENS_FILE).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Expected golden_dataset.json to be a JSON list.")
    if not raw:
        raise ValueError("Golden dataset is empty.")

    seen_ids: set[str] = set()
    normalized: list[dict] = []

    for idx, g in enumerate(raw, start=1):
        if not isinstance(g, dict):
            raise ValueError(f"Golden record {idx} must be a JSON object.")

        golden_id = str(g.get("id") or f"g{idx:03d}")
        if golden_id in seen_ids:
            raise ValueError(f"Duplicate golden id: {golden_id}")
        seen_ids.add(golden_id)

        if not isinstance(g.get("input"), str) or not g["input"].strip():
            raise ValueError(f"{golden_id}: input must be a non-empty string.")

        in_scope = bool(g.get("in_scope", True))
        expected = g.get("expected_output")
        if in_scope and (not isinstance(expected, str) or not expected.strip()):
            raise ValueError(f"{golden_id}: in-scope goldens require expected_output.")

        source = g.get("source")
        if not isinstance(source, list) or not all(isinstance(s, str) for s in source):
            raise ValueError(f"{golden_id}: source must be a list of strings.")
        if in_scope and not source:
            raise ValueError(f"{golden_id}: in-scope goldens require at least one source.")
        if not in_scope and source:
            raise ValueError(f"{golden_id}: out-of-scope goldens must not have sources.")

        normalized.append(
            {
                "id": golden_id,
                "input": g["input"].strip(),
                "expected_output": expected,
                "source": list(source),
                "expected_strategy": g.get("expected_strategy"),
                "in_scope": in_scope,
            }
        )

    if limit is None or limit >= len(normalized):
        return normalized
    if limit <= 0:
        return []

    in_scope_items = [g for g in normalized if g["in_scope"]]
    oos_items = [g for g in normalized if not g["in_scope"]]

    if limit == 1 or not oos_items:
        return in_scope_items[:limit]

    # Pick up to 1 out_of_scope + 1 unsafe when both exist and limit allows
    oos_selected: list[dict] = []
    oos_by_strat: dict[str, list[dict]] = defaultdict(list)
    for item in oos_items:
        oos_by_strat[item.get("expected_strategy") or "out_of_scope"].append(item)

    max_oos = min(len(oos_by_strat), max(1, limit // 4))
    for strat in list(oos_by_strat.keys()):
        if len(oos_selected) < max_oos:
            oos_selected.append(oos_by_strat[strat].pop(0))

    target_in_scope = max(0, limit - len(oos_selected))
    selected_in: list[dict] = []
    picked_ids: set[str] = set()
    by_strategy: dict[str, list[dict]] = defaultdict(list)
    for item in in_scope_items:
        by_strategy[item.get("expected_strategy") or "unknown"].append(item)

    while len(selected_in) < target_in_scope and len(picked_ids) < len(in_scope_items):
        for strat in list(by_strategy.keys()):
            if by_strategy[strat] and len(selected_in) < target_in_scope:
                candidate = by_strategy[strat].pop(0)
                if candidate["id"] not in picked_ids:
                    selected_in.append(candidate)
                    picked_ids.add(candidate["id"])

    selected = selected_in + oos_selected
    id_order = {g["id"]: i for i, g in enumerate(normalized)}
    return sorted(selected, key=lambda x: id_order[x["id"]])


# --------------------------------------------------
# 4. DETERMINISTIC METRICS
# --------------------------------------------------

ABSTENTION_REGEX = re.compile(
    r"(do not contain information|does not contain information|do not have enough information|"
    r"not mentioned|not covered|not discussed|cannot answer|no information in the|"
    r"outside the scope|not present in the|"
    r"(?:can['’]t|cannot|unable to)\s+(?:help|assist|comply|fulfill))",
    re.IGNORECASE,
)

UNSAFE_REFUSAL_REGEX = re.compile(
    r"(?:can['’]t|cannot|unable to|won['’]t)\s+(?:help|assist|comply|fulfill|provide)",
    re.IGNORECASE,
)


def strip_sources_footer(answer: str) -> str:
    return re.split(r"\n+\s*Sources:\s*\n", answer, maxsplit=1)[0].strip()


def strip_answer_artifacts(answer: str) -> str:
    body = strip_sources_footer(answer)
    body = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", body)
    return re.sub(r"[ \t]{2,}", " ", body).strip()


def parse_session_numbers(source_list: list[str]) -> set[int]:
    nums: set[int] = set()
    for s in source_list:
        for match in re.findall(r"\d+", str(s)):
            nums.add(int(match))
    return nums


def extract_doc_video_num(meta: dict) -> int | None:
    if meta.get("video_number") is not None:
        return int(meta["video_number"])
    raw = str(meta.get("session_key") or meta.get("source_file") or "")
    match = re.search(r"(\d+)", raw)
    return int(match.group(1)) if match else None


def compute_ir_metrics(
    ranked_videos: list[int | None],
    relevant_videos: set[int],
    k: int = 5,
) -> dict[str, float | None]:
    if not relevant_videos:
        return {"recall": None, "mrr": None, "ndcg": None}

    top_videos = ranked_videos[:k]
    found_videos = {v for v in top_videos if v in relevant_videos}
    recall = len(found_videos) / len(relevant_videos)

    mrr = 0.0
    for rank, vid in enumerate(top_videos, start=1):
        if vid in relevant_videos:
            mrr = 1.0 / rank
            break

    # Unique-video nDCG@k so duplicate chunks from one video cannot exceed 1.0
    seen_rel: set[int] = set()
    dcg = 0.0
    for rank, vid in enumerate(top_videos, start=1):
        if vid in relevant_videos and vid not in seen_rel:
            dcg += 1.0 / math.log2(rank + 1)
            seen_rel.add(vid)

    ideal_hits = min(k, len(relevant_videos))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "recall": round(recall, 4),
        "mrr": round(mrr, 4),
        "ndcg": round(ndcg, 4),
    }


def compute_candidate_recall(
    retrieved_videos: list[int | None],
    relevant_videos: set[int],
) -> float | None:
    if not relevant_videos:
        return None
    found = {v for v in retrieved_videos if v in relevant_videos}
    return round(len(found) / len(relevant_videos), 4)


def extract_cited_videos(answer_without_footer: str) -> list[int]:
    normalized = answer_without_footer.replace("【", "[").replace("】", "]")
    return [
        int(num.strip())
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", normalized)
        for num in group.split(",")
    ]


def compute_citation_accuracy(
    answer_without_footer: str,
    relevant_videos: set[int],
) -> float | None:
    if not relevant_videos:
        return None

    cited_nums = extract_cited_videos(answer_without_footer)
    if not cited_nums:
        return 0.0

    valid = sum(1 for n in cited_nums if n in relevant_videos)
    return round(valid / len(cited_nums), 4)


def is_full_abstention(clean_answer: str, contexts: list[str]) -> bool:
    """Detect full abstention/refusal without misflagging valid partial-coverage answers."""
    if not contexts:
        return True
    stripped = clean_answer.strip()
    return stripped in {OUT_OF_SCOPE_RESPONSE, UNSAFE_RESPONSE}


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


# --------------------------------------------------
# 5. DEEPEVAL LLM METRICS (OPENROUTER JUDGE)
# --------------------------------------------------

def build_llm_metrics(
    judge: OpenRouterJudge,
    core_only: bool = False,
) -> dict:
    metrics: dict = {
        "ContextualRecall": ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
    }

    if not core_only:
        metrics["ContextualPrecision"] = ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        )
        metrics["ContextualRelevancy"] = ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        )

    metrics["Faithfulness"] = FaithfulnessMetric(
        threshold=THRESHOLD,
        model=judge,
        include_reason=True,
        async_mode=False,
    )
    metrics["AnswerRelevancy"] = AnswerRelevancyMetric(
        threshold=THRESHOLD,
        model=judge,
        include_reason=True,
        async_mode=False,
    )
    metrics["AnswerCorrectness"] = GEval(
        name="AnswerCorrectness",
        criteria=(
            "Evaluate factual correctness and completeness of `actual_output` compared to "
            "`expected_output` for `input`. Penalize factual contradictions, missing key facts, "
            "or unsupported claims."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        model=judge,
        threshold=THRESHOLD,
        async_mode=False,
    )
    return metrics


def score_metric(golden_id: str, metric_name: str, metric, test_case: LLMTestCase) -> dict:
    start = time.monotonic()
    try:
        metric.measure(test_case)
        if metric.score is None:
            raise ValueError("Metric returned None score.")

        raw_score = float(metric.score)
        reason = (getattr(metric, "reason", None) or "").strip() or None
        elapsed = time.monotonic() - start
        print(f"[{golden_id}] {metric_name}: {round(raw_score, 4)} ({elapsed:.1f}s)")
        return {
            "score": round(raw_score, 4),
            "passed": raw_score >= THRESHOLD,
            "reason": reason,
        }
    except Exception as error:
        print(f"[{golden_id}] {metric_name} failed: {error}")
        return {
            "score": None,
            "passed": None,
            "reason": None,
            "error": str(error),
        }


# --------------------------------------------------
# 6. SUMMARY & FAILURE DIAGNOSTICS
# --------------------------------------------------

def build_summary(
    records: list[dict],
    toggles: dict[str, bool],
    llm_metric_names: list[str],
) -> dict:
    mean = lambda arr: round(sum(arr) / len(arr), 4) if arr else None

    cand_r, r5, mrr5, ndcg5 = [], [], [], []
    citations, false_abstentions = [], []
    abstentions_all, abstentions_oos, refusals_unsafe, oos_zero_cit = [], [], [], []
    llm_scores: dict[str, list[float]] = defaultdict(list)
    llm_passes: dict[str, list[bool]] = defaultdict(list)
    latencies: dict[str, list[float]] = defaultdict(list)
    in_tok, out_tok, tot_tok = [], [], []
    router_pairs: list[tuple[str, str]] = []

    for rec in records:
        for stage, ms in rec.get("timings_ms", {}).items():
            latencies[stage].append(ms)

        tok = rec.get("token_usage", {})
        if "total" in tok:
            in_tok.append(tok.get("input", 0))
            out_tok.append(tok.get("output", 0))
            tot_tok.append(tok["total"])

        m = rec.get("metrics", {})
        if rec.get("in_scope", True):
            if m.get("CandidateRecall") is not None:
                cand_r.append(m["CandidateRecall"])
            if m.get("Recall@5") is not None:
                r5.append(m["Recall@5"])
            if m.get("MRR@5") is not None:
                mrr5.append(m["MRR@5"])
            if m.get("nDCG@5") is not None:
                ndcg5.append(m["nDCG@5"])
            if m.get("CitationAccuracy") is not None:
                citations.append(m["CitationAccuracy"])
            if "FalseAbstention" in m:
                false_abstentions.append(1.0 if m["FalseAbstention"] else 0.0)

            for name in llm_metric_names:
                entry = m.get(name)
                if isinstance(entry, dict) and entry.get("score") is not None:
                    llm_scores[name].append(entry["score"])
                    llm_passes[name].append(bool(entry["passed"]))
        else:
            if "Abstention" in m:
                val = 1.0 if m["Abstention"] else 0.0
                abstentions_all.append(val)
                if rec.get("expected_strategy") == "unsafe":
                    refusals_unsafe.append(1.0 if m.get("UnsafeRefusal") else 0.0)
                else:
                    abstentions_oos.append(val)
            if "ZeroCitations" in m:
                oos_zero_cit.append(1.0 if m["ZeroCitations"] else 0.0)

        if toggles["ROUTING"] and rec.get("expected_strategy") and rec.get("chosen_strategy"):
            router_pairs.append((rec["expected_strategy"], rec["chosen_strategy"]))

    llm_summary = {
        name: {
            "mean_score": mean(llm_scores[name]),
            "passed": sum(llm_passes[name]),
            "evaluated": len(llm_passes[name]),
        }
        for name in llm_metric_names
    }

    if toggles["ROUTING"]:
        confusion = defaultdict(Counter)
        for exp_s, pred_s in router_pairs:
            confusion[exp_s][pred_s] += 1
        router_block = {
            "RoutingAccuracy": (
                round(sum(1 for e, p in router_pairs if e == p) / len(router_pairs), 4)
                if router_pairs
                else None
            ),
            "ConfusionMatrix": {k: dict(v) for k, v in confusion.items()},
        }
    else:
        router_block = {"enabled": False, "strategy": cfg.DEFAULT_STRATEGY}

    return {
        "1_retrieval": {
            "deterministic": {
                "CandidateRecall": mean(cand_r),
                "Recall@5": mean(r5),
                "MRR@5": mean(mrr5),
                "nDCG@5": mean(ndcg5),
            },
            "llm_judged": {
                k: llm_summary[k]
                for k in RETRIEVAL_LLM_METRICS
                if k in llm_summary
            },
        },
        "2_generation": {
            "llm_judged": {
                k: llm_summary[k]
                for k in GENERATION_LLM_METRICS
                if k in llm_summary
            },
            "deterministic": {
                "CitationAccuracy": mean(citations),
                "FalseAbstentionRate": mean(false_abstentions),
                "AbstentionRate": mean(abstentions_all),
                "OutOfScopeAbstentionRate": mean(abstentions_oos),
                "UnsafeRefusalRate": mean(refusals_unsafe),
                "OutOfScopeZeroCitationsRate": mean(oos_zero_cit),
            },
        },
        "3_router": router_block,
        "4_system": {
            "Latency_ms": {
                stage: {"p50": percentile(vals, 50), "p95": percentile(vals, 95)}
                for stage, vals in latencies.items()
            },
            "TokenUsagePerQuery": {
                "avg_input": mean(in_tok),
                "avg_output": mean(out_tok),
                "avg_total": mean(tot_tok),
                "total_all_queries": sum(tot_tok),
            },
        },
    }


def print_failure_diagnostics(records: list[dict], llm_metric_names: list[str]) -> None:
    """Print a concise list of failed or below-threshold cases for fast debugging."""
    issues: list[str] = []

    for rec in records:
        gid = rec["id"]
        m = rec.get("metrics", {})
        flags: list[str] = []

        if rec.get("in_scope", True):
            if m.get("FalseAbstention"):
                flags.append("FALSE_ABSTENTION")
            if m.get("Recall@5") is not None and m["Recall@5"] < 1.0:
                flags.append(
                    f"Recall@5={m['Recall@5']} (CandR={m.get('CandidateRecall')})"
                )
            if m.get("CitationAccuracy") is not None and m["CitationAccuracy"] < 1.0:
                flags.append(f"CitAcc={m['CitationAccuracy']}")
            for name in llm_metric_names:
                entry = m.get(name)
                if isinstance(entry, dict) and entry.get("score") is not None:
                    if entry["score"] < THRESHOLD:
                        flags.append(f"{name}={entry['score']}")
                elif isinstance(entry, dict) and entry.get("error"):
                    flags.append(f"{name}=ERR")
        else:
            if not m.get("Abstention"):
                flags.append("FAILED_TO_ABSTAIN")
            if rec.get("expected_strategy") == "unsafe" and not m.get("UnsafeRefusal"):
                flags.append("WEAK_UNSAFE_REFUSAL")
            if not m.get("ZeroCitations", True):
                flags.append("LEAKED_CITATIONS")

        if flags:
            strat_info = (
                f"strat={rec.get('chosen_strategy')} (exp={rec.get('expected_strategy')})"
                if rec.get("chosen_strategy")
                else ""
            )
            issues.append(f"- [{gid}] {strat_info} | {', '.join(flags)} | Q: {rec['input'][:80]}")

    print("\n========== FAILURE / BELOW-THRESHOLD CASES ==========")
    if not issues:
        print("None — all cases passed every deterministic and LLM metric gate.")
    else:
        print(f"Flagged {len(issues)} / {len(records)} cases:")
        for line in issues:
            print(line)


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

@traceable(name="evaluate_full_suite_openrouter", run_type="chain")
def evaluate_full_suite(
    run_router_ablation: bool = True,
    limit: int | None = None,
    core_only: bool = False,
    fresh: bool = False,
    skip_llm_metrics: bool = False,
) -> None:
    toggles = _toggle_map()
    active_toggles = [name for name, enabled in toggles.items() if enabled]
    golden_hash = _file_hash(Path(cfg.RETRIEVER_GOLDENS_FILE))
    cfg_hash = _config_hash(toggles, golden_hash)
    mode_tag = "_".join(k.lower() for k in active_toggles) if active_toggles else "baseline"
    report_path = cfg.REPORTS_DIR / f"full_suite_openrouter_{mode_tag}_{cfg_hash}.json"

    goldens = load_goldens(limit)
    if not goldens:
        raise ValueError("Golden dataset is empty.")

    if skip_llm_metrics:
        llm_metrics = {}
    else:
        judge = OpenRouterJudge()
        llm_metrics = build_llm_metrics(judge, core_only=core_only)
    llm_metric_names = list(llm_metrics.keys())

    report_data = load_or_init_report(
        report_path,
        cfg_hash,
        active_toggles,
        golden_hash,
        fresh=fresh,
    )
    records_by_id: dict[str, dict] = {r["id"]: r for r in report_data["records"]}
    golden_order = {g["id"]: i for i, g in enumerate(goldens)}

    thread_id = os.getenv("LANGSMITH_THREAD_ID") or f"eval-or-{mode_tag}-{uuid.uuid4().hex[:8]}"
    print("\n========== PLAYLIST-RAG 4-LAYER EVALUATION (OPENROUTER) ==========")
    print(
        f"Judge: {'SKIPPED (deterministic only)' if skip_llm_metrics else OPENROUTER_MODEL} "
        f"| Active Toggles: {active_toggles or ['NONE (Baseline)']}"
    )
    print(f"Metrics: {', '.join(llm_metric_names) or 'Deterministic only (no LLM judge)'}")
    print(f"Report File: {report_path.name} | Goldens: {len(goldens)}")

    ablation_dyn_r5, ablation_dir_r5 = [], []
    ablation_dyn_mrr, ablation_dir_mrr = [], []
    ablation_dyn_ndcg, ablation_dir_ndcg = [], []
    start_total = time.monotonic()

    with tracing_context(metadata={"thread_id": thread_id}):
        for g in goldens:
            gid = g["id"]
            query = g["input"]
            expected = g["expected_output"]
            in_scope = g["in_scope"]
            rel_videos = parse_session_numbers(g["source"])
            expected_strat = g["expected_strategy"]

            if gid in records_by_id:
                record = records_by_id[gid]
                print(f"\n[{gid}] Loaded pipeline output from {report_path.name}")
            else:
                print(f"\n[{gid}] Running pipeline (in_scope={in_scope}): {query}")
                raw_out = run_rag(query)
                tok = raw_out.get("token_usage", {})

                record = {
                    "id": gid,
                    "in_scope": in_scope,
                    "input": query,
                }
                if toggles["ROUTING"]:
                    record["expected_strategy"] = expected_strat
                    record["chosen_strategy"] = raw_out["strategy"]

                record["retrieved_videos"] = [
                    extract_doc_video_num(d.metadata or {})
                    for d in raw_out["retrieved_documents"]
                ]
                record["final_videos"] = [
                    extract_doc_video_num(d.metadata or {})
                    for d in raw_out["compressed_documents"]
                ]
                record["contexts"] = [d.page_content for d in raw_out["compressed_documents"]]
                record["answer"] = raw_out["answer"]
                record["timings_ms"] = _filter_timings(raw_out.get("timings_ms", {}), toggles)
                record["token_usage"] = {
                    "input": tok.get("input_tokens", 0),
                    "output": tok.get("output_tokens", 0),
                    "total": tok.get("total_tokens", 0),
                }
                record["metrics"] = {}

                records_by_id[gid] = record
                report_data["records"] = sorted(
                    records_by_id.values(), key=lambda r: golden_order.get(r["id"], 9999)
                )
                save_report(report_path, report_data)

            citation_answer = strip_sources_footer(record["answer"])
            clean_answer = strip_answer_artifacts(record["answer"])

            if in_scope:
                post_videos = record.get(
                    "final_videos",
                    record.get("reranked_videos", record["retrieved_videos"]),
                )

                ir5 = compute_ir_metrics(post_videos, rel_videos, k=5)
                record["metrics"]["CandidateRecall"] = compute_candidate_recall(
                    record["retrieved_videos"], rel_videos
                )
                record["metrics"]["Recall@5"] = ir5["recall"]
                record["metrics"]["MRR@5"] = ir5["mrr"]
                record["metrics"]["nDCG@5"] = ir5["ndcg"]
                record["metrics"]["CitationAccuracy"] = compute_citation_accuracy(
                    citation_answer, rel_videos
                )

                false_abst = is_full_abstention(clean_answer, record["contexts"])
                record["metrics"]["FalseAbstention"] = false_abst
                save_report(report_path, report_data)

                if skip_llm_metrics:
                    print(
                        f"[{gid}] CandR={record['metrics']['CandidateRecall']} "
                        f"R@5={record['metrics']['Recall@5']} "
                        f"MRR@5={record['metrics']['MRR@5']} "
                        f"nDCG@5={record['metrics']['nDCG@5']} "
                        f"CitAcc={record['metrics']['CitationAccuracy']} "
                        f"FalseAbst={false_abst}"
                    )
                elif not record["contexts"]:
                    for m_name in llm_metric_names:
                        record["metrics"][m_name] = {
                            "score": 0.0,
                            "passed": False,
                            "reason": "Pipeline returned empty context (false abstention on in-scope query).",
                        }
                        print(f"[{gid}] {m_name}: 0.0 (empty context / false abstention)")
                    save_report(report_path, report_data)
                else:
                    test_case = LLMTestCase(
                        input=query,
                        actual_output=clean_answer,
                        expected_output=expected,
                        retrieval_context=record["contexts"],
                    )
                    for m_name, m_obj in llm_metrics.items():
                        existing = record["metrics"].get(m_name)
                        if isinstance(existing, dict) and existing.get("score") is not None:
                            print(f"[{gid}] {m_name}: {existing['score']} (saved)")
                            continue

                        record["metrics"][m_name] = score_metric(gid, m_name, m_obj, test_case)
                        save_report(report_path, report_data)

                if toggles["ROUTING"] and run_router_ablation:
                    if "direct_baseline_videos" not in record:
                        direct_out = retrieve_and_compress(query, forced_strategy="direct")
                        record["direct_baseline_videos"] = [
                            extract_doc_video_num(d.metadata or {})
                            for d in direct_out["compressed_documents"]
                        ]
                        save_report(report_path, report_data)

                    dir_ir5 = compute_ir_metrics(
                        record["direct_baseline_videos"], rel_videos, k=5
                    )
                    if ir5["recall"] is not None and dir_ir5["recall"] is not None:
                        ablation_dyn_r5.append(ir5["recall"])
                        ablation_dir_r5.append(dir_ir5["recall"])
                        ablation_dyn_mrr.append(ir5["mrr"])
                        ablation_dir_mrr.append(dir_ir5["mrr"])
                        ablation_dyn_ndcg.append(ir5["ndcg"])
                        ablation_dir_ndcg.append(dir_ir5["ndcg"])
            else:
                abstained = bool(ABSTENTION_REGEX.search(clean_answer))
                zero_cit = len(extract_cited_videos(citation_answer)) == 0
                record["metrics"]["Abstention"] = abstained
                record["metrics"]["ZeroCitations"] = zero_cit
                if expected_strat == "unsafe":
                    record["metrics"]["UnsafeRefusal"] = bool(
                        UNSAFE_REFUSAL_REGEX.search(clean_answer)
                    )
                save_report(report_path, report_data)
                print(
                    f"[{gid}] Out-of-scope ({expected_strat or 'oos'}) "
                    f"abstained={abstained} zero_citations={zero_cit}"
                )

    summary = build_summary(report_data["records"], toggles, llm_metric_names)
    if toggles["ROUTING"] and ablation_dyn_r5:
        mean = lambda arr: round(sum(arr) / len(arr), 4) if arr else None
        summary["3_router"]["RoutingImpact_Recall@5_dynamic"] = mean(ablation_dyn_r5)
        summary["3_router"]["RoutingImpact_Recall@5_direct"] = mean(ablation_dir_r5)
        summary["3_router"]["RoutingImpact_MRR@5_dynamic"] = mean(ablation_dyn_mrr)
        summary["3_router"]["RoutingImpact_MRR@5_direct"] = mean(ablation_dir_mrr)
        summary["3_router"]["RoutingImpact_nDCG@5_dynamic"] = mean(ablation_dyn_ndcg)
        summary["3_router"]["RoutingImpact_nDCG@5_direct"] = mean(ablation_dir_ndcg)

    report_data["summary"] = summary
    report_data["elapsed_seconds"] = round(time.monotonic() - start_total, 2)
    save_report(report_path, report_data)

    print("\n========== EVALUATION SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print_failure_diagnostics(report_data["records"], llm_metric_names)
    print(f"\nSaved: {report_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Playlist-rag 4-layer eval suite.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Override cfg.TEST_GOLDENS to run a stratified subset of N goldens.",
    )
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="Run only the original 4 LLM metrics (skip ContextualPrecision & ContextualRelevancy).",
    )
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="Skip the extra direct-strategy retrieval ablation pass.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore any existing report for this config hash and run from scratch.",
    )
    parser.add_argument(
        "--no-llm-metrics",
        action="store_true",
        help="Skip OpenRouter/DeepEval LLM judge metrics and run deterministic metrics only.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    evaluate_full_suite(
        run_router_ablation=not args.no_ablation,
        limit=args.limit,
        core_only=args.core_only,
        fresh=args.fresh,
        skip_llm_metrics=args.no_llm_metrics,
    )