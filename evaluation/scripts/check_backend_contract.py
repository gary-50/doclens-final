from __future__ import annotations

import argparse

try:
    from evaluation.scripts.backend_contract import (
        EVALUATION_REQUIRED_OPENAPI_ENDPOINTS,
        FRONTEND_REQUIRED_OPENAPI_ENDPOINTS,
        assert_backend_contract,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from backend_contract import (
        EVALUATION_REQUIRED_OPENAPI_ENDPOINTS,
        FRONTEND_REQUIRED_OPENAPI_ENDPOINTS,
        assert_backend_contract,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument(
        "--scope",
        choices=("all", "frontend", "evaluation"),
        default="all",
        help="选择要检查的接口契约范围。",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    required = _required_endpoints(args.scope)
    assert_backend_contract(base_url, required, _missing_label(args.scope))
    print(f"后端接口契约检查通过：{base_url}（{len(required)} 个接口，scope={args.scope}）")


def _required_endpoints(scope: str) -> frozenset[tuple[str, str]]:
    if scope == "frontend":
        return FRONTEND_REQUIRED_OPENAPI_ENDPOINTS
    if scope == "evaluation":
        return EVALUATION_REQUIRED_OPENAPI_ENDPOINTS
    return FRONTEND_REQUIRED_OPENAPI_ENDPOINTS | EVALUATION_REQUIRED_OPENAPI_ENDPOINTS


def _missing_label(scope: str) -> str:
    if scope == "frontend":
        return "前端所需新接口"
    if scope == "evaluation":
        return "评测所需新接口"
    return "交付验收所需新接口"


if __name__ == "__main__":
    main()
