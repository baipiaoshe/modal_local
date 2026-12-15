"""
【进阶方案 1】Modal 远程 A100-80GB / L40S 运行最新 Qwen/Qwen4-35B-A3B-FP8。

为什么 Qwen4-35B-A3B 需要单独的脚本和镜像？
1. Qwen4-35B-A3B（2026 年 12 月发布）采用全新混合架构（Gated DeltaNet + Qwen Sparse Attention + MTP）
   并包含约 20.5GB 的 N-gram / Engram 嵌入表，官方推荐使用 Day-0 专用镜像 `vllm/vllm-openai:qwen4`。
2. FP8 权重约占 ~40GB 显存，单张 L4 (24GB) 无法原生加载；本脚本默认申请 A100-80GB（或 L40S 48GB），
   并申请 64GB 宿主机内存（memory=65536）自动承载 20.5GB 的 N-gram 嵌入表卸载。
3. Modal 按秒计费 + 缩容到 0：A100-80GB 约 $2.50/小时，免费 $30 月额度可跑约 12 小时（短时体验 10 分钟仅约 $0.42）。

部署步骤：
    # 1. 先用纯 CPU 容器预下载权重到 Volume（强烈建议！约 60GB，省去 GPU 下载费用）
    modal run modal_app/download_model.py --model-name Qwen/Qwen4-35B-A3B-FP8

    # 2. 部署 Qwen4 服务端
    modal deploy modal_app/vllm_qwen4_server.py

    # 3. 将输出的 URL (+ /v1) 填入 .env 的 MODAL_API_BASE_URL，
    #    并把 SERVED_MODEL_NAME 改为 qwen4-35b-a3b，即可复用同一套本地前端！
"""

import os
from pathlib import Path

import modal

if modal.is_local():
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass

MINUTES = 60
VLLM_PORT = 8000
HF_CACHE_DIR = "/root/.cache/huggingface"
VLLM_CACHE_DIR = "/root/.cache/vllm"


def _env(key: str, default: str, allow_empty: bool = False) -> str:
    if key not in os.environ:
        return default
    value = os.environ[key].strip()
    if value == "" and not allow_empty:
        return default
    return value


QWEN4_APP_NAME = _env("QWEN4_APP_NAME", "qwen4-35b-demo")
QWEN4_GPU = _env("QWEN4_GPU", "A100-80GB")
SCALEDOWN_WINDOW = int(_env("SCALEDOWN_WINDOW", "180"))

RUNTIME_KEYS: dict[str, tuple[str, bool]] = {
    "QWEN4_MODEL_NAME": ("Qwen/Qwen4-35B-A3B-FP8", False),
    "QWEN4_SERVED_MODEL_NAME": ("qwen4-35b-a3b", False),
    "QWEN4_MAX_MODEL_LEN": ("32768", False),
    "GPU_MEMORY_UTILIZATION": ("0.90", False),
    "VLLM_FAST_BOOT": ("true", False),
    "VLLM_API_KEY": ("", True),
    "HF_TOKEN": ("", True),
}

CONTAINER_KEY_MAP = {
    "VLLM_FAST_BOOT": "MODAL_FAST_BOOT",
}

runtime_secret_payload = {
    CONTAINER_KEY_MAP.get(key, key): _env(key, default, allow_empty=allow_empty)
    for key, (default, allow_empty) in RUNTIME_KEYS.items()
}
# 注意：Modal 要求本地与远程导入脚本时声明的 Modal 对象数量必须完全一致，
# 因此不能把 Secret 定义放在 `if modal.is_local():` 条件块内。
SECRETS = [modal.Secret.from_dict(runtime_secret_payload)]

# 直接复用 vLLM 官方 Qwen4 Day-0 镜像（已内置 Qwen4 算子与解析器），清除默认 entrypoint 供 Modal 接管
qwen4_image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen4")
    .entrypoint([])
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": HF_CACHE_DIR,
            "VLLM_CACHE_ROOT": VLLM_CACHE_DIR,
            "FLASHINFER_WORKSPACE_BASE": f"{VLLM_CACHE_DIR}/flashinfer",
            "VLLM_USE_RUST_FRONTEND": "1",
        }
    )
)

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(QWEN4_APP_NAME)


def _is_true(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@app.function(
    image=qwen4_image,
    gpu=QWEN4_GPU,
    # 关键：分配 64GB 宿主机内存，供 vLLM 自动将 20.5GB N-gram/Engram 表卸载到主存
    memory=65536,
    cpu=8,
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=20 * MINUTES,
    volumes={
        HF_CACHE_DIR: hf_cache_vol,
        VLLM_CACHE_DIR: vllm_cache_vol,
    },
    secrets=SECRETS,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * MINUTES)
def serve():
    import subprocess

    model_name = _env("QWEN4_MODEL_NAME", RUNTIME_KEYS["QWEN4_MODEL_NAME"][0])
    served_model_name = _env(
        "QWEN4_SERVED_MODEL_NAME", RUNTIME_KEYS["QWEN4_SERVED_MODEL_NAME"][0]
    )
    max_model_len = _env(
        "QWEN4_MAX_MODEL_LEN", RUNTIME_KEYS["QWEN4_MAX_MODEL_LEN"][0]
    )
    gpu_mem_util = _env(
        "GPU_MEMORY_UTILIZATION", RUNTIME_KEYS["GPU_MEMORY_UTILIZATION"][0]
    )
    fast_boot = _is_true(
        _env("MODAL_FAST_BOOT", _env("VLLM_FAST_BOOT", RUNTIME_KEYS["VLLM_FAST_BOOT"][0]))
    )
    api_key = _env("VLLM_API_KEY", "", allow_empty=True)

    cmd = [
        "vllm",
        "serve",
        model_name,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--served-model-name",
        served_model_name,
        "--tensor-parallel-size",
        "1",
        "--trust-remote-code",
        "--max-model-len",
        max_model_len,
        "--gpu-memory-utilization",
        gpu_mem_util,
        "--enable-prefix-caching",
        "--reasoning-parser",
        "qwen4",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen4",
        "--engram-config.cpu_offload",
        "true",
        "--uvicorn-log-level",
        "info",
    ]

    if fast_boot:
        cmd.extend(["--enforce-eager", "--disable-flashinfer-autotune"])

    if api_key:
        cmd.extend(["--api-key", api_key])

    safe_cmd = [
        "***" if i > 0 and cmd[i - 1] == "--api-key" else arg
        for i, arg in enumerate(cmd)
    ]
    print("[vLLM-Qwen4] Starting Qwen4-35B-A3B OpenAI-compatible server on Modal...")
    print("[vLLM-Qwen4] Command:", " ".join(safe_cmd))

    subprocess.Popen(cmd)
