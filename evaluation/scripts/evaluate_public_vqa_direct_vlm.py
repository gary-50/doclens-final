from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import default_config  # noqa: E402
from app.services.models.gateway import ModelGateway, ModelGatewayError, MissingApiKey  # noqa: E402
from evaluation.scripts.evaluate_public_vqa_real_model import (  # noqa: E402
    _final_answer_score,
    _judge_answer,
    _load_samples,
    score_answer_detail,
)


DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "public_vqa" / "chartqa_docvqa_500_each.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "evaluation" / "results" / "public_vqa"

ROW_FIELDS = [
    "sample_id",
    "dataset",
    "question",
    "gold_answers",
    "answer",
    "answer_score",
    "rule_answer_score",
    "judge_answer_score",
    "judge_verdict",
    "judge_normalized_answer",
    "judge_reason",
    "matched_gold",
    "scored_answer",
    "score_method",
    "latency_ms",
    "provider",
    "model",
    "error",
]


DIRECT_VLM_PROMPT = """
You are answering a visual question about the provided image.

Rules:
- Read the chart or document image directly.
- Answer the question using only the image.
- Return only the final short answer.
- Do not explain, cite, or add extra words unless the answer itself requires them.

Question: {question}
""".strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate direct multimodal LLM answers on ChartQA + DocVQA without DocLens retrieval."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--limit-per-dataset", type=int, default=50)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--answer-retries", type=int, default=4)
    parser.add_argument("--judge-retries", type=int, default=4)
    parser.add_argument("--skip-completed-csv", default="")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()

    config = default_config()
    if not config.has_api_key:
        raise RuntimeError("直接多模态大模型评测需要当前项目 .env 中有可用 API Key。")

    dataset_path = Path(args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = _load_samples(dataset_path, args.limit_per_dataset)
    completed_ids = _load_completed_ids(args.skip_completed_csv)
    pending = [sample for sample in samples if str(sample["id"]) not in completed_ids]

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_dir / f"public_vqa_direct_vlm_50_each_{run_id}.csv"
    md_path = out_dir / f"public_vqa_direct_vlm_50_each_{run_id}.md"

    print(
        f"Direct VLM evaluation: samples={len(pending)}/{len(samples)}, "
        f"workers={max(1, args.workers)}, provider={config.provider}, model={config.chat_model}",
        flush=True,
    )

    rows_by_index: dict[int, dict[str, Any]] = {}
    write_lock = threading.Lock()
    gateway = ModelGateway(config)
    workers = max(1, int(args.workers))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _evaluate_sample,
                index,
                len(pending),
                sample,
                gateway=gateway,
                answer_retries=args.answer_retries,
                judge_retries=args.judge_retries,
            ): index
            for index, sample in enumerate(pending, start=1)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                if args.stop_on_error:
                    raise
                sample = pending[index - 1]
                row = _error_row(sample, config=config, error=exc)
                print(f"[{index}/{len(pending)}] {sample['id']}: ERROR {str(exc)[:260]}", flush=True)
            rows_by_index[index] = row
            rows = [rows_by_index[item] for item in sorted(rows_by_index)]
            with write_lock:
                _write_csv(csv_path, rows)
                _write_markdown(md_path, rows, dataset_path=dataset_path, config=config)
            print(f"Completed {len(rows_by_index)}/{len(pending)}", flush=True)

    rows = [rows_by_index[item] for item in sorted(rows_by_index)]
    _write_csv(csv_path, rows)
    _write_markdown(md_path, rows, dataset_path=dataset_path, config=config)
    summary = _summary(rows)
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print("Accuracy:")
    for dataset, metrics in summary["datasets"].items():
        print(
            f"  {dataset}: n={metrics['n']}, accuracy={metrics['accuracy']:.3f}, "
            f"rule={metrics['rule_accuracy']:.3f}, judge={metrics['judge_accuracy']:.3f}, "
            f"errors={metrics['errors']}",
            flush=True,
        )
    print(
        f"  overall: n={summary['overall']['n']}, accuracy={summary['overall']['accuracy']:.3f}, "
        f"errors={summary['overall']['errors']}",
        flush=True,
    )


def _evaluate_sample(
    index: int,
    total: int,
    sample: dict[str, Any],
    *,
    gateway: ModelGateway,
    answer_retries: int,
    judge_retries: int,
) -> dict[str, Any]:
    print(f"[{index}/{total}] {sample['id']} {sample['dataset']}", flush=True)
    started = time.perf_counter()
    answer = _direct_answer(gateway, sample, retries=answer_retries)
    latency_ms = int((time.perf_counter() - started) * 1000)
    scoring = score_answer_detail(sample, answer)
    rule_answer_score = float(scoring["score"])
    judge_result = _judge_answer(gateway, sample, answer, retries=judge_retries)
    judge_answer_score = judge_result.get("score")
    answer_score = _final_answer_score(rule_answer_score, judge_answer_score)
    row = {
        "sample_id": sample["id"],
        "dataset": sample["dataset"],
        "question": sample["question"],
        "gold_answers": json.dumps(sample["answers"], ensure_ascii=False),
        "answer": answer,
        "answer_score": round(answer_score, 4),
        "rule_answer_score": round(rule_answer_score, 4),
        "judge_answer_score": "" if judge_answer_score is None else round(float(judge_answer_score), 4),
        "judge_verdict": judge_result.get("verdict", ""),
        "judge_normalized_answer": judge_result.get("normalized_answer", ""),
        "judge_reason": judge_result.get("reason", ""),
        "matched_gold": scoring["matched_gold"],
        "scored_answer": scoring["scored_answer"],
        "score_method": scoring["method"],
        "latency_ms": latency_ms,
        "provider": gateway.config.provider,
        "model": gateway.config.chat_model,
        "error": "",
    }
    print(
        f"  {sample['id']}: answer={row['answer_score']:.3f}, "
        f"rule={row['rule_answer_score']}, judge={row['judge_answer_score']}, "
        f"latency={latency_ms}ms",
        flush=True,
    )
    return row


def _direct_answer(gateway: ModelGateway, sample: dict[str, Any], *, retries: int) -> str:
    image_path = PROJECT_ROOT / str(sample.get("image_path") or "")
    prompt = DIRECT_VLM_PROMPT.format(question=sample.get("question", ""))
    last_error: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        try:
            answer = str(gateway.vision_chat(prompt, image_path)).strip()
            if answer:
                return answer
            last_error = RuntimeError("empty answer")
        except (MissingApiKey, ModelGatewayError, OSError, ValueError, TypeError) as exc:
            last_error = exc
        if attempt < max(1, retries):
            sleep_seconds = min(45, attempt * 5)
            print(
                f"  {sample.get('id')}: direct VLM retry {attempt}/{retries}: {str(last_error)[:220]}",
                flush=True,
            )
            time.sleep(sleep_seconds)
    raise RuntimeError(
        f"direct VLM answer failed: {str(last_error)[:450]}"
        if last_error
        else "direct VLM answer failed"
    )


def _error_row(sample: dict[str, Any], *, config: Any, error: Exception) -> dict[str, Any]:
    return {
        "sample_id": sample.get("id", ""),
        "dataset": sample.get("dataset", ""),
        "question": sample.get("question", ""),
        "gold_answers": json.dumps(sample.get("answers", []), ensure_ascii=False),
        "answer": "",
        "answer_score": 0.0,
        "rule_answer_score": 0.0,
        "judge_answer_score": "",
        "judge_verdict": "",
        "judge_normalized_answer": "",
        "judge_reason": "",
        "matched_gold": "",
        "scored_answer": "",
        "score_method": "error",
        "latency_ms": 0,
        "provider": config.provider,
        "model": config.chat_model,
        "error": str(error)[:1000],
    }


def _load_completed_ids(path_value: str) -> set[str]:
    completed: set[str] = set()
    for raw_path in str(path_value or "").split(";"):
        path_text = raw_path.strip()
        if not path_text:
            continue
        path = Path(path_text)
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                sample_id = str(row.get("sample_id") or "").strip()
                error = str(row.get("error") or "").strip()
                if sample_id and not error:
                    completed.add(sample_id)
    if completed:
        print(f"Loaded {len(completed)} completed direct-VLM rows to skip.", flush=True)
    return completed


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=ROW_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict[str, Any]], *, dataset_path: Path, config: Any) -> None:
    summary = _summary(rows)
    lines = [
        "# Direct Multimodal LLM Public VQA Evaluation",
        "",
        "## Setup",
        "",
        f"- Dataset: `{dataset_path}`",
        f"- Provider: `{config.provider}`",
        f"- Model: `{config.chat_model}`",
        f"- Method: direct image + question call, no DocLens upload, no retrieval, no evidence citations.",
        f"- Scoring: rule score + multimodal LLM judge; final answer score follows the judge when they disagree.",
        "",
        "## Accuracy",
        "",
        "| Dataset | N | Accuracy | Rule Accuracy | Judge Accuracy | Errors | Avg Latency ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for dataset, metrics in summary["datasets"].items():
        lines.append(
            "| "
            + " | ".join(
                [
                    dataset,
                    str(metrics["n"]),
                    f"{metrics['accuracy']:.3f}",
                    f"{metrics['rule_accuracy']:.3f}",
                    f"{metrics['judge_accuracy']:.3f}",
                    str(metrics["errors"]),
                    f"{metrics['latency_ms']:.0f}",
                ]
            )
            + " |"
        )
    overall = summary["overall"]
    lines.append(
        "| "
        + " | ".join(
            [
                "overall",
                str(overall["n"]),
                f"{overall['accuracy']:.3f}",
                f"{overall['rule_accuracy']:.3f}",
                f"{overall['judge_accuracy']:.3f}",
                str(overall["errors"]),
                f"{overall['latency_ms']:.0f}",
            ]
        )
        + " |"
    )
    lines.extend(["", "## Weak Cases", ""])
    for row in sorted(rows, key=lambda item: (float(item.get("answer_score") or 0), str(item.get("sample_id"))))[:12]:
        lines.append(
            f"- `{row['sample_id']}` `{row['dataset']}` score={row['answer_score']}, "
            f"rule={row['rule_answer_score']}, judge={row['judge_answer_score']}, "
            f"gold={row['gold_answers']}, answer={str(row['answer'])[:180]}, error={row['error']}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    datasets: dict[str, dict[str, Any]] = {}
    for dataset in sorted({str(row.get("dataset") or "") for row in rows if row.get("dataset")}):
        group = [row for row in rows if row.get("dataset") == dataset]
        datasets[dataset] = _metrics(group)
    return {"datasets": datasets, "overall": _metrics(rows)}


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "accuracy": _mean(rows, "answer_score"),
        "rule_accuracy": _mean(rows, "rule_answer_score"),
        "judge_accuracy": _mean([row for row in rows if row.get("judge_answer_score") not in {"", None}], "judge_answer_score"),
        "errors": sum(1 for row in rows if str(row.get("error") or "").strip()),
        "latency_ms": _mean(rows, "latency_ms"),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key) not in {"", None}]
    return statistics.mean(values) if values else math.nan


if __name__ == "__main__":
    main()
