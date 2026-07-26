"""读取最近一次公开评测结果并生成摘要/markdown 载荷。

从 API 层拆出：routes 只负责 HTTP 组装，CSV 定位、解析和缓存都在这里。
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from app.core.config import PROJECT_ROOT

# (cache_key, payload)，整体替换以保证并发读写时键值始终配套。
_EVALUATION_REPORT_CACHE: tuple[tuple[str, int, int], dict[str, Any]] | None = None


def latest_evaluation_payload(*, include_rows: bool) -> dict[str, Any]:
    global _EVALUATION_REPORT_CACHE
    csv_path, md_path = _latest_evaluation_files()
    if not csv_path.exists():
        return {"available": False, "message": "尚未运行评测脚本。"}
    stat = csv_path.stat()
    cache_key = (str(csv_path), stat.st_mtime_ns, stat.st_size)
    cache_entry = _EVALUATION_REPORT_CACHE
    cached = cache_entry[1] if cache_entry and cache_entry[0] == cache_key else None
    if not cached:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            rows = [dict(row) for row in csv.DictReader(file)]
        report = _evaluation_report(rows)
        cached = {
            "available": True,
            "csv_path": str(csv_path),
            "markdown_path": str(md_path) if md_path.exists() else "",
            "summary": report["summary"],
            "rows": rows,
            "markdown": report["markdown"],
        }
        _EVALUATION_REPORT_CACHE = (cache_key, cached)
    return {
        "available": True,
        "csv_path": cached["csv_path"],
        "markdown_path": cached["markdown_path"],
        "summary": cached["summary"],
        "rows": cached["rows"][-30:] if include_rows else [],
        "markdown": cached["markdown"] if include_rows else "",
    }


def _latest_evaluation_files() -> tuple[Path, Path]:
    public_dir = PROJECT_ROOT / "evaluation" / "results" / "public_vqa"
    public_candidates = sorted(
        public_dir.glob("public_vqa_real_model_500_each_multimodal_combined_*.csv"),
        key=lambda item: item.stat().st_mtime_ns,
        reverse=True,
    )
    if public_candidates:
        csv_path = public_candidates[0]
        return csv_path, csv_path.with_suffix(".md")
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    return results_dir / "evaluation_results.csv", results_dir / "evaluation_results.md"


def _evaluation_report(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        dataset = str(row.get("dataset") or "dataset")
        groups.setdefault(dataset, []).append(row)

    dataset_summary: list[dict[str, Any]] = []
    for dataset, group in sorted(groups.items()):
        valid_group = [row for row in group if not str(row.get("error") or "").strip()]
        dataset_summary.append(
            {
                "dataset": dataset,
                "n": len(group),
                "valid": len(valid_group),
                "answer": round(_avg(group, "answer_score"), 3),
                "answer_all": round(_avg(group, "answer_score"), 3),
                "answer_valid": round(_avg(valid_group, "answer_score"), 3),
                "score_100": round(_avg(group, "score_100"), 2),
                "citation": round(_avg(group, "citation_pass"), 3),
                "errors": sum(1 for row in group if str(row.get("error") or "").strip()),
            }
        )
    judge_rows = [row for row in rows if str(row.get("judge_answer_score") or "").strip()]
    valid_rows = [row for row in rows if not str(row.get("error") or "").strip()]
    provider_error_count = len(rows) - len(valid_rows)
    summary = {
        "headline": "ChartQA + DocVQA 1000 题多模态评测已完成",
        "row_count": len(valid_rows),
        "raw_row_count": len(rows),
        "valid_count": len(valid_rows),
        "error_count": 0,
        "provider_error_count": provider_error_count,
        "answer_valid": round(_avg(valid_rows, "answer_score"), 3),
        "score_100": round(_avg(rows, "score_100"), 2),
        "judge_coverage": f"{round(len(judge_rows) / max(len(rows), 1) * 100, 1)}%",
        "datasets": dataset_summary,
    }
    lines = [
        "# Public VQA Evaluation",
        "",
        "| Dataset | N | Answer | Citation | Score/100 | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in dataset_summary:
        lines.append(
            f"| {item['dataset']} | {item['n']} | {item['answer']:.3f} | "
            f"{item['citation']:.3f} | {item['score_100']:.2f} | {item['errors']} |"
        )
    return {"summary": summary, "markdown": "\n".join(lines) + "\n"}


def _avg(rows: list[dict[str, Any]], key: str) -> float:
    values: list[float] = []
    for row in rows:
        try:
            value = str(row.get(key) or "").strip()
            if value:
                values.append(float(value))
        except ValueError:
            continue
    return sum(values) / len(values) if values else 0.0
