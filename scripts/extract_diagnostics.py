import argparse
import json
from pathlib import Path
import re
import sys


def compact_int_lists(json_text: str) -> str:
    return re.sub(
        r"\[\s*\n(?:\s*(?:\d+|null),?\s*\n)+\s*\]",
        lambda m: "[" + ", ".join(re.findall(r"\d+|null", m.group(0))) + "]",
        json_text,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("evals/reports/full_suite_evaluation.json"))
    parser.add_argument("--goldens", type=Path, default=Path("evals/goldens/golden_dataset.json"))
    parser.add_argument("--out", type=Path, default=Path("evals/reports/diagnostic_extract.json"))
    parser.add_argument("--citation-ids", nargs="+", default=["g005", "g008", "g018"])
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    goldens = json.loads(args.goldens.read_text(encoding="utf-8"))
    citation_id_set = set(args.citation_ids)

    goldens_meta = [
        {
            "id": g.get("id"),
            "input": g.get("input"),
            "source": g.get("source"),
            "expected_strategy": g.get("expected_strategy"),
            "in_scope": g.get("in_scope", True),
        }
        for g in goldens
    ]

    recall_misses = []
    citation_drops = []

    for rec in report.get("records", []):
        metrics = rec.get("metrics", {})
        final_videos = rec.get("final_videos", rec.get("reranked_videos"))

        if rec.get("in_scope", True) and metrics.get("Recall@5") is not None and metrics["Recall@5"] < 1.0:
            recall_misses.append({
                "id": rec.get("id"),
                "chosen_strategy": rec.get("chosen_strategy"),
                "expected_strategy": rec.get("expected_strategy"),
                "Recall@5": metrics.get("Recall@5"),
                "CandidateRecall": metrics.get("CandidateRecall"),
                "retrieved_videos": rec.get("retrieved_videos", []),
                "final_videos": final_videos,
                "direct_baseline_videos": rec.get("direct_baseline_videos", []),
            })

        if rec.get("id") in citation_id_set:
            citation_drops.append({
                "id": rec.get("id"),
                "chosen_strategy": rec.get("chosen_strategy"),
                "CitationAccuracy": metrics.get("CitationAccuracy"),
                "final_videos": final_videos,
                "answer": rec.get("answer", ""),
            })

    payload = {
        "config_hash": report.get("config_hash"),
        "active_toggles": report.get("active_toggles"),
        "summary": report.get("summary"),
        "goldens_meta": goldens_meta,
        "recall_misses": recall_misses,
        "citation_drops": citation_drops,
    }

    output = compact_int_lists(json.dumps(payload, indent=2, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(output, encoding="utf-8")

    print(output)
    print(f"\nSaved {len(output)} chars to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()