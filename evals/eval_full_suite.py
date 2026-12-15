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
from rag_app.rag.pipeline import retrieve_and_compress, run_rag
from rag_app.rag.store import vectorstore

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

load_dotenv(cfg.ENV_FILE, override=True)

OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

LATEST_REPORT_FILE = cfg.REPORTS_DIR / "full_suite_latest.json"
THRESHOLD = 0.7
REQUEST_TIMEOUT = 180
RETRY_ATTEMPTS = 3


# --------------------------------------------------
# 1. OPENROUTER DEEPEVAL JUDGE
# --------------------------------------------------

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

                match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                if not match:
                    raise ValueError("OpenRouter judge did not return a valid JSON object.")

                return schema.model_validate_json(match.group())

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
# 2. TOGGLE SIGNATURE & UNIFIED SINGLE-FILE STORAGE
# --------------------------------------------------

def _toggle_map() -> dict[str, bool]:
    return {
        "ROUTING": bool(cfg.ROUTING),
        "HYBRID_SEARCH": bool(cfg.HYBRID_SEARCH),
        "RERANKING": bool(cfg.RERANKING),
        "DEDUPLICATION": bool(cfg.DEDUPLICATION),
        "COMPRESSION": bool(cfg.COMPRESSION),
    }


def _config_hash(toggles: dict[str, bool]) -> str:
    payload = {
        **toggles,
        "DEFAULT_STRATEGY": cfg.DEFAULT_STRATEGY,
        "CANDIDATE_K": int(cfg.CANDIDATE_K),
        "FINAL_K": int(cfg.FINAL_K),
        "MAX_TOP_K": int(cfg.MAX_TOP_K),
        "RERANK_SCORE_THRESHOLD": float(cfg.RERANK_SCORE_THRESHOLD),
        "MODEL": cfg.MODEL,
        "RERANKER_MODEL": cfg.RERANKER_MODEL,
        "JUDGE": OPENROUTER_MODEL,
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


def load_or_init_report(report_path: Path, config_hash: str, active_toggles: list[str]) -> dict:
    if report_path.exists():
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
            if data.get("config_hash") == config_hash and isinstance(data.get("records"), list):
                return data
        except (json.JSONDecodeError, OSError):
            pass

    return {
        "config_hash": config_hash,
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
# 3. GOLDEN LOADER (STRATIFIED FOR cfg.TEST_GOLDENS)
# --------------------------------------------------

def load_goldens(limit: int | None = None) -> list[dict]:
    if limit is None:
        limit = cfg.TEST_GOLDENS

    raw = json.loads(Path(cfg.RETRIEVER_GOLDENS_FILE).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Expected retriever_goldens.json to be a JSON list.")

    normalized = []
    for idx, g in enumerate(raw, start=1):
        src = g.get("source")
        if src is None:
            source_list = []
        elif isinstance(src, str):
            source_list = [src]
        else:
            source_list = list(src)

        normalized.append(
            {
                "id": g.get("id", f"g{idx:03d}"),
                "input": g["input"],
                "expected_output": g["expected_output"],
                "source": source_list,
                "expected_strategy": g.get("expected_strategy"),
                "in_scope": bool(g.get("in_scope", True)),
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

    target_in_scope = limit - 1
    selected_in: list[dict] = []
    seen_ids: set[str] = set()
    by_strategy: dict[str, list[dict]] = defaultdict(list)
    for item in in_scope_items:
        by_strategy[item.get("expected_strategy") or "unknown"].append(item)

    while len(selected_in) < target_in_scope and len(seen_ids) < len(in_scope_items):
        for strat in list(by_strategy.keys()):
            if by_strategy[strat] and len(selected_in) < target_in_scope:
                candidate = by_strategy[strat].pop(0)
                if candidate["id"] not in seen_ids:
                    selected_in.append(candidate)
                    seen_ids.add(candidate["id"])

    selected = selected_in + oos_items[:1]
    id_order = {g["id"]: i for i, g in enumerate(normalized)}
    return sorted(selected, key=lambda x: id_order[x["id"]])


# --------------------------------------------------
# 4. DETERMINISTIC METRICS
# --------------------------------------------------

def strip_sources_footer(answer: str) -> str:
    return re.split(r"\n+Sources:\n", answer, maxsplit=1)[0].strip()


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


def compute_ir_metrics(ranked_videos: list[int | None], relevant_videos: set[int], k: int) -> dict:
    if not relevant_videos:
        return {"hit": None, "recall": None, "mrr": None, "ndcg": None}

    top_videos = ranked_videos[:k]
    hits_bool = [v in relevant_videos for v in top_videos]

    hit = 1.0 if any(hits_bool) else 0.0
    found_videos = {v for v in top_videos if v in relevant_videos}
    recall = len(found_videos) / len(relevant_videos)

    mrr = 0.0
    for rank, is_rel in enumerate(hits_bool, start=1):
        if is_rel:
            mrr = 1.0 / rank
            break

    dcg = sum(
        (1.0 if rel else 0.0) / math.log2(rank + 1)
        for rank, rel in enumerate(hits_bool, start=1)
    )
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(top_videos)) + 1))
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit": round(hit, 4),
        "recall": round(recall, 4),
        "mrr": round(mrr, 4),
        "ndcg": round(ndcg, 4),
    }


def compute_citation_accuracy(clean_answer: str, relevant_videos: set[int]) -> float | None:
    if not relevant_videos:
        return None

    cited_nums = [
        int(num.strip())
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", clean_answer)
        for num in group.split(",")
    ]
    if not cited_nums:
        return 0.0

    valid = sum(1 for n in cited_nums if n in relevant_videos)
    return round(valid / len(cited_nums), 4)


ABSTENTION_REGEX = re.compile(
    r"(do not contain information|do not have enough information|not mentioned|"
    r"not covered|not discussed|cannot answer|no information in the|"
    r"outside the scope|not present in the)",
    re.IGNORECASE,
)


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def measure_sha256_indexing_skip_rate() -> dict:
    indexed_hashes: set[str] = set()
    try:
        raw = vectorstore.get(include=["metadatas"])
        for meta in raw.get("metadatas") or []:
            if meta and meta.get("file_hash"):
                indexed_hashes.add(str(meta["file_hash"]))
    except Exception:
        pass

    if not cfg.TRANSCRIPTS_DIR.exists():
        return {
            "total_files": 0,
            "skipped_unchanged": 0,
            "reembedded": 0,
            "skip_rate": None,
        }

    files = sorted(cfg.TRANSCRIPTS_DIR.glob("*.txt"))
    skipped = sum(
        1 for fp in files if hashlib.sha256(fp.read_bytes()).hexdigest() in indexed_hashes
    )
    return {
        "total_files": len(files),
        "skipped_unchanged": skipped,
        "reembedded": len(files) - skipped,
        "skip_rate": round(skipped / len(files), 4) if files else None,
    }


# --------------------------------------------------
# 5. DEEPEVAL LLM METRICS (OPENROUTER JUDGE)
# --------------------------------------------------

def build_llm_metrics(judge: OpenRouterJudge) -> dict:
    return {
        "ContextualRecall": ContextualRecallMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "ContextualPrecision": ContextualPrecisionMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "ContextualRelevancy": ContextualRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "Faithfulness": FaithfulnessMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "AnswerRelevancy": AnswerRelevancyMetric(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        ),
        "AnswerCorrectness": GEval(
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
        ),
    }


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
# 6. SUMMARY AGGREGATION
# --------------------------------------------------

def build_summary(records: list[dict], toggles: dict[str, bool], llm_metric_names: list[str]) -> dict:
    mean = lambda arr: round(sum(arr) / len(arr), 4) if arr else None

    r20, r5, hit5, mrr5, ndcg5, citations, abstentions = [], [], [], [], [], [], []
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
            if "Recall@20" in m and m["Recall@20"] is not None:
                r20.append(m["Recall@20"])
            if "Recall@5" in m and m["Recall@5"] is not None:
                r5.append(m["Recall@5"])
                hit5.append(m["Hit@5"])
                mrr5.append(m["MRR@5"])
                ndcg5.append(m["nDCG@5"])
            if "CitationAccuracy" in m and m["CitationAccuracy"] is not None:
                citations.append(m["CitationAccuracy"])

            for name in llm_metric_names:
                entry = m.get(name)
                if isinstance(entry, dict) and entry.get("score") is not None:
                    llm_scores[name].append(entry["score"])
                    llm_passes[name].append(bool(entry["passed"]))
        else:
            if "Abstention" in m:
                abstentions.append(1.0 if m["Abstention"] else 0.0)

        if toggles["ROUTING"] and rec.get("expected_strategy") and rec.get("chosen_strategy"):
            router_pairs.append((rec["expected_strategy"], rec["chosen_strategy"]))

    det_retrieval = {}
    if toggles["RERANKING"]:
        det_retrieval["Recall@20"] = mean(r20)
    det_retrieval.update(
        {
            "Recall@5": mean(r5),
            "Hit@5": mean(hit5),
            "MRR@5": mean(mrr5),
            "nDCG@5": mean(ndcg5),
        }
    )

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
            "deterministic": det_retrieval,
            "llm_judged": {
                k: llm_summary[k]
                for k in ("ContextualRecall", "ContextualPrecision", "ContextualRelevancy")
            },
        },
        "2_generation": {
            "llm_judged": {
                k: llm_summary[k]
                for k in ("Faithfulness", "AnswerRelevancy", "AnswerCorrectness")
            },
            "deterministic": {
                "CitationAccuracy": mean(citations),
                "AbstentionRate": mean(abstentions),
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
            "IncrementalIndexing_SHA256": measure_sha256_indexing_skip_rate(),
        },
    }


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

@traceable(name="evaluate_full_suite_openrouter", run_type="chain")
def evaluate_full_suite(run_router_ablation: bool = True) -> None:
    toggles = _toggle_map()
    active_toggles = [name for name, enabled in toggles.items() if enabled]
    cfg_hash = _config_hash(toggles)
    mode_tag = "_".join(k.lower() for k in active_toggles) if active_toggles else "baseline"
    report_path = cfg.REPORTS_DIR / f"full_suite_openrouter_{mode_tag}_{cfg_hash}.json"

    goldens = load_goldens(cfg.TEST_GOLDENS)
    if not goldens:
        raise ValueError("Golden dataset is empty.")

    judge = OpenRouterJudge()
    llm_metrics = build_llm_metrics(judge)
    llm_metric_names = list(llm_metrics.keys())

    report_data = load_or_init_report(report_path, cfg_hash, active_toggles)
    records_by_id: dict[str, dict] = {r["id"]: r for r in report_data["records"]}
    golden_order = {g["id"]: i for i, g in enumerate(goldens)}

    thread_id = os.getenv("LANGSMITH_THREAD_ID") or f"eval-or-{mode_tag}-{uuid.uuid4().hex[:8]}"
    print("\n========== PLAYLIST-RAG 4-LAYER EVALUATION (OPENROUTER) ==========")
    print(f"Judge: {OPENROUTER_MODEL} | Active Toggles: {active_toggles or ['NONE (Basic RAG Baseline)']}")
    print(f"Report File: {report_path.name} | Goldens: {len(goldens)}")

    ablation_dyn_r5, ablation_dir_r5 = [], []
    ablation_dyn_mrr, ablation_dir_mrr = [], []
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
                if toggles["RERANKING"]:
                    record["reranked_videos"] = [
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

            clean_answer = strip_sources_footer(record["answer"])

            if in_scope:
                if toggles["RERANKING"]:
                    ir20 = compute_ir_metrics(record["retrieved_videos"], rel_videos, k=20)
                    record["metrics"]["Recall@20"] = ir20["recall"]
                    post_videos = record.get("reranked_videos", record["retrieved_videos"])
                else:
                    post_videos = record["retrieved_videos"]

                ir5 = compute_ir_metrics(post_videos, rel_videos, k=5)
                record["metrics"]["Recall@5"] = ir5["recall"]
                record["metrics"]["Hit@5"] = ir5["hit"]
                record["metrics"]["MRR@5"] = ir5["mrr"]
                record["metrics"]["nDCG@5"] = ir5["ndcg"]
                record["metrics"]["CitationAccuracy"] = compute_citation_accuracy(
                    clean_answer, rel_videos
                )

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
            else:
                record["metrics"]["Abstention"] = bool(ABSTENTION_REGEX.search(clean_answer))
                save_report(report_path, report_data)
                print(f"[{gid}] Out-of-scope abstained={record['metrics']['Abstention']}")

    summary = build_summary(report_data["records"], toggles, llm_metric_names)
    if toggles["ROUTING"] and ablation_dyn_r5:
        mean = lambda arr: round(sum(arr) / len(arr), 4) if arr else None
        summary["3_router"]["RoutingImpact_Recall@5_dynamic"] = mean(ablation_dyn_r5)
        summary["3_router"]["RoutingImpact_Recall@5_direct"] = mean(ablation_dir_r5)
        summary["3_router"]["RoutingImpact_MRR@5_dynamic"] = mean(ablation_dyn_mrr)
        summary["3_router"]["RoutingImpact_MRR@5_direct"] = mean(ablation_dir_mrr)

    report_data["summary"] = summary
    report_data["elapsed_seconds"] = round(time.monotonic() - start_total, 2)
    save_report(report_path, report_data)

    print("\n========== EVALUATION SUMMARY ==========")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved: {report_path}")


if __name__ == "__main__":
    evaluate_full_suite()