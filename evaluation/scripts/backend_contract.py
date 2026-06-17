from __future__ import annotations

import json
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


Endpoint = tuple[str, str]

FRONTEND_REQUIRED_OPENAPI_ENDPOINTS = frozenset(
    {
        ("GET", "/api/health"),
        ("GET", "/api/samples"),
        ("GET", "/api/projects"),
        ("POST", "/api/projects"),
        ("GET", "/api/projects/{project_id}"),
        ("GET", "/api/documents"),
        ("GET", "/api/documents/{document_id}"),
        ("POST", "/api/documents/upload"),
        ("POST", "/api/documents/{document_id}/prepare"),
        ("GET", "/api/documents/{document_id}/status"),
        ("DELETE", "/api/documents/{document_id}"),
        ("GET", "/api/projects/{project_id}/sessions"),
        ("POST", "/api/projects/{project_id}/sessions"),
        ("PATCH", "/api/projects/{project_id}/sessions/{session_id}"),
        ("DELETE", "/api/projects/{project_id}/sessions/{session_id}"),
        ("GET", "/api/projects/{project_id}/messages"),
        ("POST", "/api/projects/{project_id}/ask"),
        ("GET", "/api/evaluation/latest"),
    }
)

EVALUATION_REQUIRED_OPENAPI_ENDPOINTS = frozenset(
    {
        ("GET", "/api/health"),
        ("POST", "/api/projects"),
        ("GET", "/api/projects/{project_id}"),
        ("POST", "/api/documents/upload"),
        ("POST", "/api/documents/{document_id}/prepare"),
        ("GET", "/api/documents/{document_id}/status"),
        ("POST", "/api/documents/{document_id}/ask"),
        ("POST", "/api/projects/{project_id}/ask"),
        ("GET", "/api/evaluation/latest"),
        ("GET", "/api/evaluation/latest/markdown"),
    }
)


def missing_backend_contract_endpoints(openapi: dict[str, Any], required_endpoints: Iterable[Endpoint]) -> list[str]:
    paths = openapi.get("paths") or {}
    missing: list[str] = []
    for method, path in sorted((_normalise_endpoint(item) for item in required_endpoints), key=lambda item: (item[1], item[0])):
        operations = paths.get(path) or {}
        if method not in {str(key).upper() for key in operations.keys()}:
            missing.append(f"{method} {path}")
    return missing


def fetch_openapi(base_url: str) -> dict[str, Any]:
    openapi_url = base_url.rstrip("/") + "/openapi.json"
    try:
        with urlopen(openapi_url, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"无法读取后端 OpenAPI：{openapi_url}。请确认后端已启动且 --base-url 指向当前项目服务。错误：{exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"后端 OpenAPI 返回格式异常：{openapi_url}")
    return payload


def assert_backend_contract(base_url: str, required_endpoints: Iterable[Endpoint], missing_label: str) -> None:
    missing = missing_backend_contract_endpoints(fetch_openapi(base_url), required_endpoints)
    if missing:
        preview = ", ".join(missing[:5])
        more = f" 等 {len(missing)} 个路由" if len(missing) > 5 else ""
        raise SystemExit(
            f"当前 --base-url 的后端缺少{missing_label}：{preview}{more}。"
            "请重启当前代码版本的后端，或换用没有旧 uvicorn 占用的端口。"
        )


def _normalise_endpoint(endpoint: Endpoint) -> Endpoint:
    method, path = endpoint
    return method.upper(), path
