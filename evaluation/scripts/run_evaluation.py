from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests

try:
    from evaluation.scripts.backend_contract import (
        EVALUATION_REQUIRED_OPENAPI_ENDPOINTS,
        assert_backend_contract,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from backend_contract import EVALUATION_REQUIRED_OPENAPI_ENDPOINTS, assert_backend_contract

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.services.evaluation import format_evaluation_markdown


MODES = ["text", "summary", "multimodal"]
STRUCTURED_TYPES = {"chart", "table", "formula", "figure"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--dataset", default="evaluation/datasets/sample_questions.json")
    parser.add_argument("--out-dir", default="evaluation/results")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    assert_backend_contract(base_url, EVALUATION_REQUIRED_OPENAPI_ENDPOINTS, "评测所需新接口")
    dataset_path = Path(args.dataset)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(dataset_path)

    document_ids: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for item in questions:
        document_id = resolve_document_id(base_url, item, document_ids)
        for mode in MODES:
            started = time.perf_counter()
            response = requests.post(
                f"{base_url}/api/documents/{document_id}/ask",
                json={"question": item["question"], "mode": mode, "top_k": 6},
                timeout=180,
            )
            response.raise_for_status()
            data = response.json()
            latency_ms = int((time.perf_counter() - started) * 1000)
            answer = data.get("answer", "")
            citation_audit = data.get("citation_audit") or {}
            evidence = data.get("evidence") or []
            pages = [entry.get("page_no") for entry in evidence]
            types = [entry.get("type") for entry in evidence]
            bbox_types = [entry.get("type") for entry in evidence if entry.get("bbox")]
            expected_types = item.get("expected_types", [])
            expected_answer_terms = item.get("expected_answer_terms", [])
            rows.append(
                {
                    "question_id": item["id"],
                    "document_id": document_id,
                    "mode": mode,
                    "question": item["question"],
                    "difficulty": item.get("difficulty", ""),
                    "source_type": item.get("source_type", ""),
                    "stress_focus": item.get("stress_focus", ""),
                    "mode_hint": item.get("mode_hint", ""),
                    "expected_pages": json.dumps(item.get("expected_pages", []), ensure_ascii=False),
                    "retrieved_pages": json.dumps(pages, ensure_ascii=False),
                    "expected_types": json.dumps(expected_types, ensure_ascii=False),
                    "retrieved_types": json.dumps(types, ensure_ascii=False),
                    "retrieved_bbox_types": json.dumps(bbox_types, ensure_ascii=False),
                    "recall_at_k": recall(item.get("expected_pages", []), pages),
                    "type_hit": recall(expected_types, types),
                    "bbox_hit": bbox_hit(expected_types, evidence),
                    "answer_hit": answer_hit(expected_answer_terms, answer),
                    "citation_pass": 1.0 if citation_audit.get("status") == "passed" else 0.0,
                    "citation_status": citation_audit.get("status") or "missing",
                    "latency_ms": latency_ms,
                    "answer": answer,
                }
            )

    csv_path = out_dir / "evaluation_results.csv"
    md_path = out_dir / "evaluation_results.md"
    write_csv(csv_path, rows)
    write_markdown(md_path, rows)
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


def load_questions(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        questions = data.get("questions")
        if questions is None and isinstance(data.get("dataset"), dict):
            questions = data["dataset"].get("questions")
        if isinstance(questions, list):
            return questions
    raise ValueError(f"{path} must contain a question list or an object with a questions list")


def resolve_document_id(base_url: str, item: dict[str, Any], cache: dict[str, str]) -> str:
    explicit_document_id = str(item.get("document_id") or "").strip()
    if explicit_document_id:
        ensure_document_ready(base_url, explicit_document_id)
        return explicit_document_id
    sample_id = str(item.get("document") or "demo")
    document_id = cache.get(sample_id)
    if not document_id:
        document_id = load_and_prepare_sample(base_url, sample_id)
        cache[sample_id] = document_id
    return document_id


def ensure_document_ready(base_url: str, document_id: str) -> None:
    response = requests.get(f"{base_url}/api/documents/{document_id}/status", timeout=20)
    response.raise_for_status()
    data = response.json()
    status = data["document"]["status"]
    if status == "ready":
        return
    if status == "processing":
        wait_until_ready(base_url, document_id)
        return
    raise RuntimeError(f"document {document_id} is {status}; prepare it before running evaluation")


def load_and_prepare_sample(base_url: str, sample_id: str) -> str:
    response = requests.post(
        f"{base_url}/api/documents/sample",
        json={"sample_id": sample_id},
        timeout=60,
    )
    response.raise_for_status()
    document_id = response.json()["document"]["id"]
    response = requests.post(
        f"{base_url}/api/documents/{document_id}/prepare",
        json={
            "use_visual_api": True,
            "use_api_embeddings": False,
            "max_pages": 16,
            "top_k": 6,
        },
        timeout=60,
    )
    response.raise_for_status()
    wait_until_ready(base_url, document_id)
    return document_id


def wait_until_ready(base_url: str, document_id: str) -> None:
    for _ in range(180):
        response = requests.get(f"{base_url}/api/documents/{document_id}/status", timeout=20)
        response.raise_for_status()
        data = response.json()
        status = data["document"]["status"]
        if status == "ready":
            return
        if status == "failed":
            job = data.get("job") or {}
            raise RuntimeError(job.get("error_message") or "prepare failed")
        time.sleep(1)
    raise TimeoutError("prepare timed out")


def recall(expected: list[Any], retrieved: list[Any]) -> float:
    if not expected:
        return None
    expected_set = set(expected)
    retrieved_set = set(retrieved)
    return len(expected_set & retrieved_set) / len(expected_set)


def bbox_hit(expected_types: list[Any], evidence: list[dict[str, Any]]) -> float:
    expected_structured = {str(item) for item in expected_types} & STRUCTURED_TYPES
    if not expected_structured:
        return None
    for entry in evidence:
        if entry.get("type") in expected_structured and entry.get("bbox"):
            return 1.0
    return 0.0


def answer_hit(expected_terms: list[Any], answer: str) -> float:
    terms = [str(term).strip().lower() for term in expected_terms if str(term).strip()]
    if not terms:
        return None
    lowered = answer.lower()
    return 1.0 if all(term in lowered for term in terms) else 0.0


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(format_evaluation_markdown(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
