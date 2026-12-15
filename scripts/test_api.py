"""
命令行连通性 & 速度基准测试脚本（使用官方 OpenAI Python SDK 调用 Modal 远程 vLLM）。

用途：
    在打开聊天机器人前端之前，先在终端快速验证：
    1. MODAL_API_BASE_URL 与 VLLM_API_KEY 是否配置正确
    2. Modal L4 容器冷启动是否成功
    3. 流式输出、Gemma 4 / Qwen4 思考内容、首字延迟 (TTFT) 和吞吐速度 (tokens/s)

运行方式：
    python scripts/test_api.py
    python scripts/test_api.py "用三句话介绍什么是 Serverless GPU"
"""

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")


def main():
    base_url = os.environ.get("MODAL_API_BASE_URL", "").strip().rstrip("/")
    if not base_url or "your-workspace" in base_url or "你的workspace" in base_url:
        print("[ERROR] 请先部署 Modal 服务，并将生成的 URL (+ /v1) 填入 .env 中的 MODAL_API_BASE_URL")
        sys.exit(1)

    if "modal.com/apps/" in base_url or (
        "://modal.com" in base_url and ".modal.run" not in base_url
    ):
        print("[ERROR] MODAL_API_BASE_URL 填成了 Modal 控制台网页地址，而非推理接口地址！")
        print("        请复制 `modal deploy` 输出中 `Created Function serve` 下方以 `.modal.run` 结尾的链接，并在末尾加上 `/v1`。")
        print("        正确示例：https://xxxx--gemma4-l4-demo-serve.us-east.modal.run/v1")
        sys.exit(1)

    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"

    api_key = os.environ.get("VLLM_API_KEY", "").strip() or "EMPTY"
    model = os.environ.get("SERVED_MODEL_NAME", "gemma-4-12b").strip()
    timeout = float(os.environ.get("REQUEST_TIMEOUT", "300"))

    prompt = (
        " ".join(sys.argv[1:]).strip()
        if len(sys.argv) > 1
        else "你好！请用 3 句话介绍一下你自己，并说明 Serverless GPU 的最大优势。"
    )

    print("=" * 60)
    print(f"目标地址 : {base_url}")
    print(f"目标模型 : {model}")
    print(f"超时时间 : {int(timeout)}s（覆盖 Modal 冷启动等待）")
    print("=" * 60)

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    print("\n[1/2] 检查 /v1/models（若容器处于休眠状态，此处会触发冷启动，请耐心等待约 40~120 秒）...")
    t0 = time.perf_counter()
    models = client.models.list()
    model_ids = [m.id for m in models.data]
    print(f"      成功！远端可用模型: {model_ids}（耗时 {time.perf_counter() - t0:.2f}s）")

    print(f"\n[2/2] 发送流式对话测试：{prompt}\n")
    req_start = time.perf_counter()
    first_token_at: float | None = None
    in_thinking = False
    completion_tokens = 0
    chunk_tokens = 0

    stream = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一个专业、简洁的中文 AI 助手。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=1024,
        stream=True,
        stream_options={"include_usage": True},
    )

    for chunk in stream:
        if getattr(chunk, "usage", None) and chunk.usage.completion_tokens:
            completion_tokens = chunk.usage.completion_tokens

        if not chunk.choices:
            continue

        delta = chunk.choices[0].delta
        reasoning = getattr(delta, "reasoning_content", None) or getattr(
            delta, "reasoning", None
        )
        content = delta.content

        if (reasoning or content) and first_token_at is None:
            first_token_at = time.perf_counter()

        if reasoning:
            if not in_thinking:
                print("\n--- [深度思考开始] ---")
                in_thinking = True
            print(reasoning, end="", flush=True)
            chunk_tokens += 1

        if content:
            if in_thinking:
                print("\n--- [深度思考结束] ---\n")
                in_thinking = False
            print(content, end="", flush=True)
            chunk_tokens += 1

    total_time = time.perf_counter() - req_start
    ttft = (first_token_at - req_start) if first_token_at else total_time
    gen_time = max((time.perf_counter() - first_token_at) if first_token_at else total_time, 0.001)
    tokens = completion_tokens or chunk_tokens

    print("\n\n" + "=" * 60)
    print(f"首字延迟 (TTFT) : {ttft:.2f}s")
    print(f"生成速度        : {tokens / gen_time:.1f} tokens/s（共 {tokens} tokens）")
    print(f"总耗时          : {total_time:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
