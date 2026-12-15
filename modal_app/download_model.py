"""
【省钱必备】使用纯 CPU 容器预先将 Hugging Face 模型权重下载到 Modal Volume。

为什么建议先运行本脚本，再部署 GPU 服务？
1. 大模型权重通常在 8GB~60GB 左右，如果在 GPU 容器里首次下载，等待下载的几分钟都在按 GPU 单价扣费。
2. 用纯 CPU 容器下载到持久化 Volume（hf-cache）后，费用几乎可以忽略不计（不到 1 美分）。
3. 之后 GPU 容器启动时直接从本地挂载的 Volume 读取权重，冷启动速度大幅提升！

使用方式：
    # 下载 .env 中默认配置的 MODEL_NAME（默认 Google Gemma 4 12B QAT INT4）
    modal run modal_app/download_model.py

    # 或命令行临时指定其他模型（例如进阶方案 1 的 Qwen4-35B-A3B-FP8）
    modal run modal_app/download_model.py --model-name Qwen/Qwen4-35B-A3B-FP8
"""

import os
import time
from pathlib import Path

import modal

# 仅在本地解析脚本时读取 .env（远程容器内不依赖 python-dotenv）
if modal.is_local():
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    except ImportError:
        pass

DEFAULT_MODEL_NAME = os.environ.get(
    "MODEL_NAME", "cyankiwi/gemma-4-12B-it-qat-AWQ-INT4"
)
HF_CACHE_DIR = "/root/.cache/huggingface"

# 仅注入 HF_TOKEN（如未填写则为空字典）
_secret_dict: dict[str, str] = {}
if modal.is_local() and os.environ.get("HF_TOKEN"):
    _secret_dict["HF_TOKEN"] = os.environ["HF_TOKEN"]

SECRETS = [modal.Secret.from_dict(_secret_dict)] if _secret_dict else []

# 轻量纯 CPU 镜像 + hf_transfer 高速多线程下载
downloader_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub[hf_transfer]>=0.30.0")
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
        }
    )
)

# 与 vllm_server.py / vllm_qwen4_server.py 共享同一个持久化 Volume
hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

app = modal.App("modal-model-downloader")


@app.function(
    image=downloader_image,
    cpu=4,
    memory=8192,
    timeout=45 * 60,
    volumes={HF_CACHE_DIR: hf_cache_vol},
    secrets=SECRETS,
)
def download_weights(model_name: str) -> str:
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    print(f"[Downloader] 开始在 Modal 纯 CPU 容器中下载模型: {model_name}")
    print(f"[Downloader] 目标 Volume 目录: {HF_CACHE_DIR}")

    start = time.time()
    local_dir = snapshot_download(
        repo_id=model_name,
        token=token,
    )
    # 关键：写入 Modal Volume 后必须 commit()，确保变更持久化供 GPU 容器读取
    hf_cache_vol.commit()
    elapsed = time.time() - start

    print(f"[Downloader] 下载并提交 Volume 完成！耗时: {elapsed:.1f}s")
    print(f"[Downloader] 缓存路径: {local_dir}")
    return local_dir


@app.local_entrypoint()
def main(model_name: str = DEFAULT_MODEL_NAME):
    print(f"准备预下载模型到 Modal Volume (hf-cache): {model_name}")
    path = download_weights.remote(model_name)
    print(f"全部完成！云端缓存路径: {path}")
    if "Qwen4" in model_name or "qwen4" in model_name:
        print("下一步请运行: modal deploy modal_app/vllm_qwen4_server.py")
    else:
        print("下一步请运行: modal deploy modal_app/vllm_server.py")
