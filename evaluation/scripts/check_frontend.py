from __future__ import annotations

import argparse
import asyncio
from typing import Any

try:
    from evaluation.scripts.backend_contract import FRONTEND_REQUIRED_OPENAPI_ENDPOINTS, assert_backend_contract
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from backend_contract import FRONTEND_REQUIRED_OPENAPI_ENDPOINTS, assert_backend_contract

try:
    from playwright.async_api import async_playwright
except ImportError as exc:  # pragma: no cover - exercised only on missing optional dependency
    raise SystemExit(
        "缺少可选依赖 Playwright。请先运行：\n"
        "python -m pip install playwright\n"
        "python -m playwright install chromium"
    ) from exc


async def check_frontend(base_url: str) -> dict[str, Any]:
    console_errors: list[str] = []
    page_errors: list[str] = []
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch()
        page = await browser.new_page(viewport={"width": 1440, "height": 900})
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))

        await page.goto(base_url, wait_until="networkidle", timeout=45000)
        await page.locator(".dl-shell").wait_for(state="visible", timeout=30000)
        await page.locator(".dl-eval-card").wait_for(state="visible", timeout=30000)
        await page.locator(".dl-demo-card").wait_for(state="visible", timeout=30000)
        await page.locator(".dl-docs-card").wait_for(state="visible", timeout=30000)
        await page.locator(".dl-chat-card").wait_for(state="visible", timeout=30000)
        await page.locator(".dl-question-row textarea").wait_for(state="visible", timeout=30000)

        document_count = await page.locator(".dl-doc-row").count()
        evaluation_card_count = await page.locator(".dl-eval-card").count()
        demo_card_count = await page.locator(".dl-demo-card").count()
        chat_card_count = await page.locator(".dl-chat-card").count()
        session_panel_count = await page.locator(".dl-session-panel").count()
        new_chat_count = await page.get_by_role("button", name="New chat").count()
        upload_control_count = await page.locator('input[type="file"]').count()
        settings_count = await page.get_by_role("button", name="Settings").count()
        removed_tool_count = await page.locator(".nb-tool-chip, .nb-compare-btn, .nb-mode-btn").count()

        mobile = await browser.new_page(viewport={"width": 390, "height": 844})
        await mobile.goto(base_url, wait_until="networkidle", timeout=45000)
        await mobile.locator(".dl-shell").wait_for(state="visible", timeout=30000)
        mobile_evaluation_count = await mobile.locator(".dl-eval-card").count()
        mobile_chat_count = await mobile.locator(".dl-question-row textarea").count()

        await browser.close()

    fatal_console_errors = [
        error
        for error in console_errors
        if not any(ignored in error for ignored in ("favicon", "ResizeObserver loop"))
    ]
    return {
        "document_count": document_count,
        "evaluation_card_count": evaluation_card_count,
        "demo_card_count": demo_card_count,
        "chat_card_count": chat_card_count,
        "session_panel_count": session_panel_count,
        "new_chat_count": new_chat_count,
        "upload_control_count": upload_control_count,
        "settings_count": settings_count,
        "removed_tool_count": removed_tool_count,
        "mobile_evaluation_count": mobile_evaluation_count,
        "mobile_chat_count": mobile_chat_count,
        "console_errors": fatal_console_errors,
        "page_errors": page_errors,
    }


def assert_frontend_health(result: dict[str, Any]) -> None:
    failures: list[str] = []
    if result["evaluation_card_count"] == 0:
        failures.append("未找到 ChartQA + DocVQA 评测结果卡片。")
    if result["demo_card_count"] == 0:
        failures.append("未找到人工 demo 文档区。")
    if result["chat_card_count"] == 0:
        failures.append("未找到项目问答区。")
    if result["session_panel_count"] == 0 or result["new_chat_count"] == 0:
        failures.append("未找到会话管理区或新建会话按钮。")
    if result["upload_control_count"] == 0:
        failures.append("未找到文件上传控件。")
    if result["removed_tool_count"] != 0:
        failures.append("页面仍暴露已删除的三模式/Compare/工具入口。")
    if result["settings_count"] == 0:
        failures.append("未找到设置按钮。")
    if result["mobile_evaluation_count"] == 0 or result["mobile_chat_count"] == 0:
        failures.append("移动端主界面缺少评测卡片或提问输入框。")
    if result["console_errors"]:
        failures.append("浏览器控制台存在错误：" + " | ".join(result["console_errors"][:3]))
    if result["page_errors"]:
        failures.append("页面脚本异常：" + " | ".join(result["page_errors"][:3]))
    if failures:
        raise SystemExit("前端自检失败：\n- " + "\n- ".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:5173")
    parser.add_argument(
        "--api-base-url",
        default="http://127.0.0.1:8010",
        help="当前 FastAPI 后端地址，用于检查前端依赖的接口契约。",
    )
    args = parser.parse_args()

    frontend_url = args.base_url
    api_url = args.api_base_url.rstrip("/")
    assert_backend_contract(api_url, FRONTEND_REQUIRED_OPENAPI_ENDPOINTS, "前端核心流程所需接口")
    result = asyncio.run(check_frontend(frontend_url))
    assert_frontend_health(result)
    print(
        "前端自检通过："
        f"{frontend_url}（documents={result['document_count']}，evaluation={result['evaluation_card_count']}，api={api_url}）"
    )


if __name__ == "__main__":
    main()
