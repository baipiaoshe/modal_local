"""
本地开源 AI 聊天机器人 Web 服务（FastAPI 代理 + 静态聊天界面）。

为什么加一层本地代理而不是浏览器直连 Modal URL？
1. 安全：VLLM_API_KEY 仅保存在本地 .env，不会暴露在浏览器前端代码中。
2. 零 CORS 烦恼：浏览器只请求同源的 localhost，不触发跨域拦截。
3. 友好处理冷启动：延长超时（默认 300s），向前端实时反馈 Modal L4 唤醒状态与速度指标。

启动方式：
    ./start_chat.sh
    # 或
    python frontend/server.py
"""

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

load_dotenv(ROOT_DIR / ".env")


def _normalize_base_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if not url:
        return ""
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def _get_config() -> dict[str, Any]:
    # 每次动态重载 .env，修改配置后无需重启即可生效
    load_dotenv(ROOT_DIR / ".env", override=True)
    raw_url = os.environ.get("MODAL_API_BASE_URL", "").strip()
    is_placeholder = (
        not raw_url
        or "your-workspace" in raw_url
        or "你的workspace" in raw_url
    )
    is_dashboard_url = "modal.com/apps/" in raw_url or (
        "://modal.com" in raw_url and ".modal.run" not in raw_url
    )
    return {
        "base_url": _normalize_base_url(raw_url),
        "is_configured": not is_placeholder,
        "is_dashboard_url": is_dashboard_url,
        "api_key": os.environ.get("VLLM_API_KEY", "").strip(),
        "model": os.environ.get("SERVED_MODEL_NAME", "gemma-4-12b").strip()
        or "gemma-4-12b",
        "model_repo": os.environ.get(
            "MODEL_NAME", "cyankiwi/gemma-4-12B-it-qat-AWQ-INT4"
        ).strip(),
        "gpu": os.environ.get("MODAL_GPU", "L4").strip(),
        "scaledown_window": int(os.environ.get("SCALEDOWN_WINDOW", "180") or "180"),
        "timeout": float(os.environ.get("REQUEST_TIMEOUT", "300") or "300"),
        "host": os.environ.get("LOCAL_CHAT_HOST", "127.0.0.1").strip(),
        "port": int(os.environ.get("LOCAL_CHAT_PORT", "7860") or "7860"),
    }


def _auth_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


app = FastAPI(title="Modal Local AI Chat")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
async def get_public_config():
    cfg = _get_config()
    return {
        "configured": cfg["is_configured"],
        "base_url": cfg["base_url"] if cfg["is_configured"] else "",
        "model": cfg["model"],
        "model_repo": cfg["model_repo"],
        "gpu": cfg["gpu"],
        "scaledown_window": cfg["scaledown_window"],
        "has_api_key": bool(cfg["api_key"]),
        "timeout": cfg["timeout"],
    }


@app.get("/api/health")
async def check_modal_health(wake: bool = False):
    """
    探测 Modal 远端 vLLM 服务状态。
    - wake=false：短超时探测（6s），用于快速判断容器当前是否热启动在线
    - wake=true ：长超时探测（最多 REQUEST_TIMEOUT），用于主动唤醒冷启动中的 L4 容器
    """
    cfg = _get_config()
    if not cfg["is_configured"]:
        return JSONResponse(
            status_code=200,
            content={
                "status": "unconfigured",
                "message": "尚未在 .env 中填写 MODAL_API_BASE_URL",
            },
        )
    if cfg["is_dashboard_url"]:
        return JSONResponse(
            status_code=200,
            content={
                "status": "error",
                "message": "填错了地址：请填 `Created Function serve` 下方以 `.modal.run` 结尾的链接 (+ /v1)，不要填 `modal.com/apps/...` 控制台地址",
            },
        )

    probe_timeout = cfg["timeout"] if wake else 6.0
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=probe_timeout) as client:
            resp = await client.get(
                f"{cfg['base_url']}/models",
                headers=_auth_headers(cfg["api_key"]),
            )
        latency = round(time.perf_counter() - t0, 2)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("id") for m in data.get("data", []) if isinstance(m, dict)]
            return {
                "status": "online",
                "latency_s": latency,
                "models": models,
                "message": f"Modal {cfg['gpu']} 在线（响应 {latency}s）",
            }
        if resp.status_code == 401:
            return {
                "status": "auth_error",
                "latency_s": latency,
                "message": "API Key 验证失败 (401)，请检查 .env 中的 VLLM_API_KEY 是否与部署时一致",
            }
        return {
            "status": "error",
            "latency_s": latency,
            "message": f"远端返回 HTTP {resp.status_code}: {resp.text[:200]}",
        }
    except httpx.TimeoutException:
        return {
            "status": "cold",
            "message": "Modal 容器当前可能处于休眠（缩容到 0）或正在冷启动加载模型，发消息或点击「唤醒」即可启动",
        }
    except httpx.RequestError as exc:
        return {
            "status": "error",
            "message": f"无法连接 Modal 远端地址: {exc}",
        }


@app.post("/api/chat")
async def chat_proxy(request: Request):
    cfg = _get_config()
    if not cfg["is_configured"]:
        raise HTTPException(
            status_code=400,
            detail="请先在 .env 中填写部署 Modal 后生成的 MODAL_API_BASE_URL",
        )
    if cfg["is_dashboard_url"]:
        raise HTTPException(
            status_code=400,
            detail="MODAL_API_BASE_URL 填成了 Modal 控制台网页地址（modal.com/apps/...），请改为 `Created Function serve` 下方以 `.modal.run` 结尾的地址并加上 `/v1`",
        )

    body = await request.json()
    messages = body.get("messages", [])
    if not isinstance(messages, list) or not messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")

    model = body.get("model") or cfg["model"]
    temperature = float(body.get("temperature", 0.7))
    max_tokens = int(body.get("max_tokens", 2048))
    enable_thinking = body.get("enable_thinking", True)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    # 兼容 Gemma 4 / Qwen4 / Qwen3 思考模式开关（vLLM chat_template_kwargs）
    if isinstance(enable_thinking, bool):
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

    url = f"{cfg['base_url']}/chat/completions"
    headers = _auth_headers(cfg["api_key"])

    async def event_stream():
        req_start = time.perf_counter()
        first_token_time: float | None = None
        chunk_count = 0
        final_usage: dict[str, Any] | None = None

        try:
            timeout = httpx.Timeout(
                connect=30.0,
                read=cfg["timeout"],
                write=30.0,
                pool=30.0,
            )
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST", url, headers=headers, json=payload
                ) as resp:
                    if resp.status_code != 200:
                        err_text = (await resp.aread()).decode("utf-8", errors="replace")
                        err_msg = f"Modal 返回 HTTP {resp.status_code}"
                        if resp.status_code == 401:
                            err_msg = "鉴权失败 (401)：请检查 .env 中的 VLLM_API_KEY 是否正确"
                        elif resp.status_code == 404:
                            err_msg = f"接口或模型不存在 (404)：请检查 MODAL_API_BASE_URL 与 SERVED_MODEL_NAME ({model})"
                        elif resp.status_code in (502, 503, 504):
                            err_msg = f"Modal 正在冷启动或网关超时 ({resp.status_code})，请稍后重试"
                        err_event = {
                            "type": "error",
                            "message": f"{err_msg}\n详情：{err_text[:300]}",
                        }
                        yield f"data: {json.dumps(err_event, ensure_ascii=False)}\n\n"
                        return

                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if chunk.get("usage"):
                            final_usage = chunk["usage"]

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}

                        # 兼容不同版本 vLLM 的思考字段名（reasoning_content / reasoning）
                        reasoning = (
                            delta.get("reasoning_content")
                            or delta.get("reasoning")
                            or ""
                        )
                        content = delta.get("content") or ""

                        if (reasoning or content) and first_token_time is None:
                            first_token_time = time.perf_counter()

                        if reasoning:
                            chunk_count += 1
                            yield f"data: {json.dumps({'type': 'reasoning', 'delta': reasoning}, ensure_ascii=False)}\n\n"

                        if content:
                            chunk_count += 1
                            yield f"data: {json.dumps({'type': 'content', 'delta': content}, ensure_ascii=False)}\n\n"

            total_time = max(time.perf_counter() - req_start, 0.001)
            ttft = (
                round(first_token_time - req_start, 2)
                if first_token_time is not None
                else round(total_time, 2)
            )
            gen_time = (
                max(time.perf_counter() - first_token_time, 0.001)
                if first_token_time is not None
                else total_time
            )
            completion_tokens = (
                final_usage.get("completion_tokens")
                if isinstance(final_usage, dict)
                else None
            )
            effective_tokens = completion_tokens if completion_tokens else chunk_count
            tps = round(effective_tokens / gen_time, 1) if effective_tokens > 0 else 0.0

            done_event = {
                "type": "done",
                "metrics": {
                    "ttft_s": ttft,
                    "total_s": round(total_time, 2),
                    "tokens_per_s": tps,
                    "completion_tokens": completion_tokens,
                    "prompt_tokens": (
                        final_usage.get("prompt_tokens")
                        if isinstance(final_usage, dict)
                        else None
                    ),
                },
            }
            yield f"data: {json.dumps(done_event, ensure_ascii=False)}\n\n"

        except httpx.TimeoutException:
            timeout_sec = int(cfg["timeout"])
            timeout_msg = f"请求超时（>{timeout_sec}s）。若是首次冷启动，可在 Modal 控制台查看容器启动日志后重试。"
            yield f"data: {json.dumps({'type': 'error', 'message': timeout_msg}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            err_msg = f"代理请求异常: {exc}"
            yield f"data: {json.dumps({'type': 'error', 'message': err_msg}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    cfg = _get_config()
    print("=" * 64)
    print("  Modal Local AI Chat — 本地开源 AI 聊天机器人前端")
    print("=" * 64)
    print(f"  本地访问地址 : http://{cfg['host']}:{cfg['port']}")
    print(f"  目标 GPU     : Modal {cfg['gpu']}")
    print(f"  默认模型     : {cfg['model']} ({cfg['model_repo']})")
    if cfg["is_configured"]:
        print(f"  Modal API    : {cfg['base_url']}")
    else:
        print("  [提示] 尚未配置 MODAL_API_BASE_URL，请先部署 Modal 并编辑 .env")
    print("=" * 64)

    uvicorn.run(
        app,
        host=cfg["host"],
        port=cfg["port"],
        log_level="info",
    )
