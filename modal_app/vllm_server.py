"""
Modal 远程 L4 GPU + vLLM OpenAI 兼容推理服务（默认跑 Google Gemma 4 12B INT4）。

特点：
- 使用单张 NVIDIA L4 (24GB 显存)，按秒计费，闲置超过 SCALEDOWN_WINDOW 自动缩容到 0（不扣费）
- 默认运行 Google 最新开源的 Gemma 4（cyankiwi/gemma-4-12B-it-qat-AWQ-INT4），显存仅占 ~9GB，稳跑 32K 上下文
- 挂载持久化 Volume（hf-cache & vllm-cache），避免每次冷启动重复下载权重
- 完整兼容 OpenAI `/v1/chat/completions` 和 `/v1/models` 接口，原生支持 Gemma 4 思考模式与工具调用解析
- 自动读取本地 `.env` 参数并通过 Modal Secret 安全注入容器（修改模型或参数无需重建镜像）

常用命令：
    # 1. 临时开发调试（终端关闭后服务停止，适合边看日志边调参）
    modal serve modal_app/vllm_server.py

    # 2. 长期部署（生成固定公网 URL，无人访问时自动缩容到 0 不花钱）
    modal deploy modal_app/vllm_server.py
"""

import os
from pathlib import Path

import modal

# 本地执行 modal serve / deploy 时加载项目根目录的 .env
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


# 部署期静态配置（决定 App 名、GPU 规格和缩容窗口）
MODAL_APP_NAME = _env("MODAL_APP_NAME", "gemma4-l4-demo")
MODAL_GPU = _env("MODAL_GPU", "L4")
SCALEDOWN_WINDOW = int(_env("SCALEDOWN_WINDOW", "180"))

# 运行期参数：在本地打包进 Modal Secret 注入远程容器，保证远程容器与本地 .env 保持一致，
# 同时不把 VLLM_API_KEY / HF_TOKEN 写死进 Docker 镜像层。
# (默认值, 是否允许在 .env 中显式留空)
RUNTIME_KEYS: dict[str, tuple[str, bool]] = {
    "MODEL_NAME": ("cyankiwi/gemma-4-12B-it-qat-AWQ-INT4", False),
    "SERVED_MODEL_NAME": ("gemma-4-12b", False),
    "MAX_MODEL_LEN": ("32768", False),
    "GPU_MEMORY_UTILIZATION": ("0.90", False),
    "QUANTIZATION": ("auto", True),
    "KV_CACHE_DTYPE": ("auto", False),
    "LANGUAGE_MODEL_ONLY": ("true", False),
    "REASONING_PARSER": ("gemma4", True),
    "TOOL_CALL_PARSER": ("gemma4", True),
    "VLLM_FAST_BOOT": ("true", False),
    "VLLM_API_KEY": ("", True),
    "HF_TOKEN": ("", True),
}

# 避免把自定义开关以 VLLM_ 开头注入容器导致 vLLM 启动报未知环境变量警告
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

# 构建 vLLM 容器镜像（Gemma 4 需 vllm >= 0.19.0；首次部署会自动构建并云端缓存）
vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm>=0.19.0",
        "huggingface-hub[hf_transfer]>=0.30.0",
        "transformers>=4.53.0",
    )
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": HF_CACHE_DIR,
            "VLLM_CACHE_ROOT": VLLM_CACHE_DIR,
            # 将 FlashInfer JIT 编译产物持久化到 vllm-cache Volume，避免每次冷启动重编（省 ~2-3 分钟）
            "FLASHINFER_WORKSPACE_BASE": f"{VLLM_CACHE_DIR}/flashinfer",
        }
    )
)

# 持久化存储卷：缓存模型权重和 vLLM 编译产物，大幅加快冷启动
hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(MODAL_APP_NAME)


def _is_true(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


@app.function(
    image=vllm_image,
    gpu=MODAL_GPU,
    scaledown_window=SCALEDOWN_WINDOW,
    timeout=15 * MINUTES,
    volumes={
        HF_CACHE_DIR: hf_cache_vol,
        VLLM_CACHE_DIR: vllm_cache_vol,
    },
    secrets=SECRETS,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * MINUTES)
def serve():
    import subprocess

    model_name = _env("MODEL_NAME", RUNTIME_KEYS["MODEL_NAME"][0])
    served_model_name = _env("SERVED_MODEL_NAME", RUNTIME_KEYS["SERVED_MODEL_NAME"][0])
    max_model_len = _env("MAX_MODEL_LEN", RUNTIME_KEYS["MAX_MODEL_LEN"][0])
    gpu_mem_util = _env(
        "GPU_MEMORY_UTILIZATION", RUNTIME_KEYS["GPU_MEMORY_UTILIZATION"][0]
    )
    quantization = _env(
        "QUANTIZATION", RUNTIME_KEYS["QUANTIZATION"][0], allow_empty=True
    )
    kv_cache_dtype = _env("KV_CACHE_DTYPE", RUNTIME_KEYS["KV_CACHE_DTYPE"][0])
    language_model_only = _is_true(
        _env("LANGUAGE_MODEL_ONLY", RUNTIME_KEYS["LANGUAGE_MODEL_ONLY"][0])
    )
    reasoning_parser = _env(
        "REASONING_PARSER", RUNTIME_KEYS["REASONING_PARSER"][0], allow_empty=True
    )
    tool_call_parser = _env(
        "TOOL_CALL_PARSER", RUNTIME_KEYS["TOOL_CALL_PARSER"][0], allow_empty=True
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
        "--max-model-len",
        max_model_len,
        "--gpu-memory-utilization",
        gpu_mem_util,
        "--uvicorn-log-level",
        "info",
    ]

    if quantization and quantization.lower() != "auto":
        cmd.extend(["--quantization", quantization])

    if kv_cache_dtype and kv_cache_dtype.lower() != "auto":
        cmd.extend(["--kv-cache-dtype", kv_cache_dtype])

    if language_model_only:
        cmd.append("--language-model-only")

    if reasoning_parser:
        cmd.extend(["--reasoning-parser", reasoning_parser])

    if tool_call_parser:
        cmd.extend(["--enable-auto-tool-choice", "--tool-call-parser", tool_call_parser])

    if fast_boot:
        # 跳过 CUDA Graph 捕获，换取更快的 Serverless 冷启动
        cmd.append("--enforce-eager")

    if api_key:
        cmd.extend(["--api-key", api_key])

    # 日志打印启动命令时自动脱敏 API Key
    safe_cmd = [
        "***" if i > 0 and cmd[i - 1] == "--api-key" else arg
        for i, arg in enumerate(cmd)
    ]
    print("[vLLM] Starting OpenAI-compatible server on Modal GPU...")
    print("[vLLM] Command:", " ".join(safe_cmd))

    subprocess.Popen(cmd)
