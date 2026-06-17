from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_ROOT / "evaluation" / "datasets" / "public_vqa" / "chartqa_docvqa_100_each.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results" / "public_vqa"
DEFAULT_REUSE_MAP = DEFAULT_RESULTS_DIR / "public_vqa_document_map_20260616_194901.json"
DEFAULT_OUTPUT_MAP = DEFAULT_RESULTS_DIR / "public_vqa_document_map_100_each.json"
DEFAULT_PROJECT_ID = "proj_31e064fc4d574801"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload and prepare public ChartQA/DocVQA image documents without running QA evaluation."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--project-id", default=DEFAULT_PROJECT_ID)
    parser.add_argument("--reuse-document-map", default=str(DEFAULT_REUSE_MAP))
    parser.add_argument("--output-document-map", default=str(DEFAULT_OUTPUT_MAP))
    parser.add_argument("--limit-per-dataset", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--prepare-retries", type=int, default=4)
    parser.add_argument("--upload-retries", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--poll-seconds", type=int, default=360)
    parser.add_argument("--no-api-embeddings", action="store_true")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    output_map_path = Path(args.output_document_map)
    output_map_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path = output_map_path.with_suffix(".failures.json")

    _require_backend(base_url)
    _require_project(base_url, args.project_id)
    samples = _load_samples(Path(args.dataset), args.limit_per_dataset)
    document_map = _load_document_map(Path(args.reuse_document_map))
    document_map.update(_load_document_map(output_map_path))
    failures: list[dict[str, Any]] = []
    state_lock = threading.Lock()
    document_locks: dict[str, threading.Lock] = {}

    print(
        f"Preparing {len(samples)} samples into project {args.project_id}; "
        f"starting map size={len(document_map)}; workers={args.workers}",
        flush=True,
    )

    def run_one(index: int, sample: dict[str, Any]) -> dict[str, Any]:
        return _prepare_sample(
            index,
            len(samples),
            sample,
            base_url=base_url,
            project_id=args.project_id,
            document_map=document_map,
            failures=failures,
            output_map_path=output_map_path,
            failures_path=failures_path,
            state_lock=state_lock,
            document_locks=document_locks,
            top_k=args.top_k,
            use_api_embeddings=not args.no_api_embeddings,
            upload_retries=args.upload_retries,
            prepare_retries=args.prepare_retries,
            poll_seconds=args.poll_seconds,
        )

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(run_one, index, sample): str(sample["id"])
            for index, sample in enumerate(samples, start=1)
        }
        completed = 0
        for future in as_completed(futures):
            completed += 1
            sample_id = futures[future]
            try:
                result = future.result()
                print(
                    f"Completed {completed}/{len(samples)}: "
                    f"{sample_id} {result['status']} {result.get('document_id', '')}",
                    flush=True,
                )
            except Exception as exc:
                failure = {
                    "sample_id": sample_id,
                    "dataset": "",
                    "document_id": "",
                    "error": f"unhandled worker failure: {exc}",
                    "time": datetime.now().isoformat(timespec="seconds"),
                }
                with state_lock:
                    failures.append(failure)
                    _write_json(failures_path, failures)
                print(f"Completed {completed}/{len(samples)}: {sample_id} FAILED {str(exc)[:260]}", flush=True)

    _write_json(output_map_path, document_map)
    _write_json(failures_path, failures)
    print(f"Wrote {output_map_path} ({len(document_map)} mappings)")
    print(f"Wrote {failures_path} ({len(failures)} failures)")


def _prepare_sample(
    index: int,
    total: int,
    sample: dict[str, Any],
    *,
    base_url: str,
    project_id: str,
    document_map: dict[str, str],
    failures: list[dict[str, Any]],
    output_map_path: Path,
    failures_path: Path,
    state_lock: threading.Lock,
    document_locks: dict[str, threading.Lock],
    top_k: int,
    use_api_embeddings: bool,
    upload_retries: int,
    prepare_retries: int,
    poll_seconds: int,
) -> dict[str, Any]:
    sample_id = str(sample["id"])
    image_path = PROJECT_ROOT / str(sample["image_path"])
    print(f"[{index}/{total}] {sample_id}", flush=True)
    try:
        with state_lock:
            document_id = document_map.get(sample_id)
        if not document_id:
            document_id = _document_id_for_file(image_path)
            document_lock = _get_document_lock(document_id, document_locks, state_lock)
            with document_lock:
                with state_lock:
                    document_id = document_map.get(sample_id) or document_id
                document = _get_document(base_url, document_id)
                if not document:
                    document_id = _upload_document(
                        base_url,
                        project_id,
                        image_path,
                        upload_retries=upload_retries,
                    )
                    print(f"  {sample_id} uploaded -> {document_id}", flush=True)
                else:
                    print(f"  {sample_id} reused existing document -> {document_id}", flush=True)
            with state_lock:
                document_map[sample_id] = document_id
                _write_json(output_map_path, document_map)

        document_lock = _get_document_lock(document_id, document_locks, state_lock)
        with document_lock:
            status = _document_status(base_url, document_id)
            if status == "ready":
                print(f"  {sample_id} ready; skip prepare ({document_id})", flush=True)
                return {"sample_id": sample_id, "status": "ready-skip", "document_id": document_id}

            _prepare_document(
                base_url,
                document_id,
                top_k=top_k,
                use_api_embeddings=use_api_embeddings,
                prepare_retries=prepare_retries,
                poll_seconds=poll_seconds,
            )
            print(f"  {sample_id} prepared -> {document_id}", flush=True)
        with state_lock:
            document_map[sample_id] = document_id
            _write_json(output_map_path, document_map)
        return {"sample_id": sample_id, "status": "prepared", "document_id": document_id}
    except Exception as exc:
        with state_lock:
            failure = {
                "sample_id": sample_id,
                "dataset": sample.get("dataset", ""),
                "document_id": document_map.get(sample_id, ""),
                "error": str(exc),
                "time": datetime.now().isoformat(timespec="seconds"),
            }
            failures.append(failure)
            _write_json(failures_path, failures)
        print(f"  {sample_id} FAILED: {str(exc)[:260]}", flush=True)
        return {"sample_id": sample_id, "status": "failed", "document_id": failure["document_id"]}


def _get_document_lock(
    document_id: str,
    document_locks: dict[str, threading.Lock],
    state_lock: threading.Lock,
) -> threading.Lock:
    with state_lock:
        document_lock = document_locks.get(document_id)
        if document_lock is None:
            document_lock = threading.Lock()
            document_locks[document_id] = document_lock
        return document_lock

def _require_backend(base_url: str) -> None:
    health = _get_json(f"{base_url}/api/health")
    print(
        "Backend: "
        f"provider={health.get('provider')} chat_model={health.get('chat_model')} "
        f"embedding_model={health.get('embedding_model')} has_api_key={health.get('has_api_key')}",
        flush=True,
    )


def _require_project(base_url: str, project_id: str) -> None:
    response = requests.get(f"{base_url}/api/projects/{project_id}", timeout=30)
    response.raise_for_status()
    project = response.json().get("project") or {}
    print(f"Project: {project.get('id')} {project.get('name')}", flush=True)


def _load_samples(path: Path, limit_per_dataset: int) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_samples = payload["samples"] if isinstance(payload, dict) else payload
    samples: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for sample in raw_samples:
        dataset = str(sample["dataset"])
        if counts.get(dataset, 0) >= limit_per_dataset:
            continue
        samples.append(sample)
        counts[dataset] = counts.get(dataset, 0) + 1
    return samples


def _load_document_map(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(key): str(value) for key, value in data.items()}


def _document_id_for_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _get_document(base_url: str, document_id: str) -> dict[str, Any] | None:
    response = requests.get(f"{base_url}/api/documents/{document_id}", timeout=30)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json().get("document") or {}


def _document_status(base_url: str, document_id: str) -> str:
    response = requests.get(f"{base_url}/api/documents/{document_id}/status", timeout=30)
    if response.status_code == 404:
        return "missing"
    response.raise_for_status()
    payload = response.json()
    return str((payload.get("document") or {}).get("status") or "missing")


def _upload_document(base_url: str, project_id: str, image_path: Path, *, upload_retries: int) -> str:
    last_error: Exception | None = None
    for attempt in range(1, upload_retries + 1):
        try:
            with image_path.open("rb") as file:
                response = requests.post(
                    f"{base_url}/api/documents/upload",
                    params={"project_id": project_id},
                    files={"file": (image_path.name, file, "image/png")},
                    timeout=120,
                )
            response.raise_for_status()
            return str(response.json()["document"]["id"])
        except Exception as exc:
            last_error = exc
            if attempt >= upload_retries:
                break
            time.sleep(attempt * 5)
    assert last_error is not None
    raise last_error


def _prepare_document(
    base_url: str,
    document_id: str,
    *,
    top_k: int,
    use_api_embeddings: bool,
    prepare_retries: int,
    poll_seconds: int,
) -> None:
    payload = {
        "max_pages": 1,
        "top_k": top_k,
        "use_visual_api": True,
        "use_api_embeddings": use_api_embeddings,
        "force_rebuild_visual": False,
    }
    last_error: Exception | None = None
    for attempt in range(1, prepare_retries + 1):
        try:
            response = requests.post(
                f"{base_url}/api/documents/{document_id}/prepare",
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            _wait_until_ready(base_url, document_id, poll_seconds=poll_seconds)
            return
        except Exception as exc:
            last_error = exc
            if attempt >= prepare_retries:
                break
            print(f"  prepare retry {attempt}/{prepare_retries}: {str(exc)[:220]}", flush=True)
            time.sleep(attempt * 10)
    assert last_error is not None
    raise last_error


def _wait_until_ready(base_url: str, document_id: str, *, poll_seconds: int) -> None:
    for _ in range(poll_seconds):
        payload = _get_json(f"{base_url}/api/documents/{document_id}/status")
        document = payload.get("document") or {}
        status = str(document.get("status") or "")
        if status == "ready":
            return
        if status == "failed":
            job = payload.get("job") or {}
            raise RuntimeError(f"prepare failed: {job.get('error_message') or job}")
        time.sleep(1)
    raise TimeoutError(f"prepare timed out for {document_id}")


def _get_json(url: str) -> dict[str, Any]:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.json()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
