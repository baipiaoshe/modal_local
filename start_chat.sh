#!/usr/bin/env bash
# 一键启动本地开源 AI 聊天机器人前端页面（对接 Modal 远程大模型）

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -d ".venv" ]]; then
    echo "[ERROR] 未检测到 .venv 虚拟环境，请先运行: ./setup_env.sh"
    exit 1
fi

if [[ ! -f ".env" ]]; then
    echo "[WARN] 未检测到 .env 文件，已为你从 .env.example 复制，请先填好 MODAL_API_BASE_URL 后重启。"
    cp .env.example .env
fi

source .venv/bin/activate
exec python frontend/server.py
