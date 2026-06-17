from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterable

from datasets import load_dataset
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = PROJECT_ROOT / "evaluation" / "datasets" / "public_vqa"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download small ChartQA and DocVQA samples for DocLens evaluation.")
    parser.add_argument("--count", type=int, default=30, help="Samples to download from each dataset.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    samples: list[dict[str, Any]] = []
    samples.extend(_chartqa_samples(args.count, images_dir))
    samples.extend(_docvqa_samples(args.count, images_dir))

    dataset = {
        "description": (
            f"{args.count} ChartQA + {args.count} DocVQA public samples for testing DocLens task 3: "
            "document understanding and multimodal retrieval QA."
        ),
        "count_by_dataset": {
            "chartqa": sum(1 for item in samples if item["dataset"] == "chartqa"),
            "docvqa": sum(1 for item in samples if item["dataset"] == "docvqa"),
        },
        "samples": samples,
    }
    output_path = out_dir / f"chartqa_docvqa_{args.count}_each.json"
    output_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")
    print(json.dumps(dataset["count_by_dataset"], ensure_ascii=False))


def _chartqa_samples(count: int, images_dir: Path) -> list[dict[str, Any]]:
    dataset = load_dataset("HuggingFaceM4/ChartQA", split="test", streaming=True)
    samples: list[dict[str, Any]] = []
    for index, row in enumerate(_take(dataset, count), start=1):
        sample_id = f"chartqa_{index:03d}"
        image_path = images_dir / f"{sample_id}.png"
        _save_image(row["image"], image_path)
        samples.append(
            {
                "id": sample_id,
                "dataset": "chartqa",
                "source": "HuggingFaceM4/ChartQA:test",
                "image_path": _relative_to_project(image_path),
                "question": str(row["query"]),
                "answers": [str(answer) for answer in row.get("label", [])],
                "question_types": ["chart"],
                "metric": "relaxed_accuracy",
            }
        )
    return samples


def _docvqa_samples(count: int, images_dir: Path) -> list[dict[str, Any]]:
    dataset = load_dataset("lmms-lab/DocVQA", "DocVQA", split="validation", streaming=True)
    samples: list[dict[str, Any]] = []
    for index, row in enumerate(_take(dataset, count), start=1):
        sample_id = f"docvqa_{index:03d}"
        image_path = images_dir / f"{sample_id}.png"
        _save_image(row["image"], image_path)
        samples.append(
            {
                "id": sample_id,
                "dataset": "docvqa",
                "source": "lmms-lab/DocVQA:DocVQA:validation",
                "image_path": _relative_to_project(image_path),
                "question": str(row["question"]),
                "answers": [str(answer) for answer in row.get("answers", [])],
                "question_types": [str(item) for item in row.get("question_types", [])],
                "doc_id": str(row.get("docId", "")),
                "question_id": str(row.get("questionId", "")),
                "metric": "anls",
            }
        )
    return samples


def _take(dataset: Iterable[dict[str, Any]], count: int) -> Iterable[dict[str, Any]]:
    accepted = 0
    for row in dataset:
        if accepted >= count:
            break
        answers = row.get("label") or row.get("answers") or []
        question = row.get("query") or row.get("question") or ""
        if not question or not answers:
            continue
        accepted += 1
        yield row
    if accepted < count:
        raise RuntimeError(f"Only found {accepted} usable samples; requested {count}.")


def _save_image(image: Image.Image, path: Path) -> None:
    image = image.convert("RGB")
    image.save(path, format="PNG")


def _relative_to_project(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


if __name__ == "__main__":
    main()
