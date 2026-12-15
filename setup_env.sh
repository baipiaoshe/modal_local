#!/usr/bin/env bash
# ==============================================================================
# 本地 Python 环境一键配置脚本（支持 macOS / Linux）
# 功能：
#   1. 检查 Python 3.10+ 环境
#   2. 创建项目隔离虚拟环境 .venv（若已安装 uv 则自动使用 uv 加速）
#   3. 安装 requirements.txt 中的本地依赖（modal / openai / fastapi / httpx 等）
#   4. 自动从 .env.example 生成 .env（如尚不存在）
#   5. 检查 Modal 登录状态并给出下一步操作指引
# ==============================================================================

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

VENV_DIR="$PROJECT_DIR/.venv"
MIN_PY_MINOR=10

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
CYAN='\033[0;36m'
NC='\033[0m'

info()  { echo -e "${CYAN}[INFO]${NC} $*"; }
ok()    { echo -e "${GREEN}[OK]${NC} $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*" >&2; }

echo "============================================================"
echo "  Modal 远程 L4 大模型演示项目 — 本地 Python 环境配置脚本"
echo "============================================================"

# 1. 查找合适的 Python 3.10+ 解释器
PYTHON_BIN=""
for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        ver="$("$candidate" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
        major="${ver%%.*}"
        minor="${ver##*.}"
        if [[ "$major" -eq 3 && "$minor" -ge "$MIN_PY_MINOR" ]]; then
            PYTHON_BIN="$candidate"
            ok "检测到 Python $ver ($("$candidate" --version 2>&1))"
            break
        fi
    fi
done

if [[ -z "$PYTHON_BIN" ]]; then
    error "未找到 Python 3.10 及以上版本！"
    echo "请先安装 Python 3.10~3.12（macOS 可运行: brew install python@3.12）。"
    exit 1
fi

# 2. 创建虚拟环境并安装依赖
if command -v uv >/dev/null 2>&1; then
    info "检测到 uv，使用 uv 快速创建虚拟环境并安装依赖..."
    if [[ ! -d "$VENV_DIR" ]]; then
        uv venv "$VENV_DIR" --python "$PYTHON_BIN"
    else
        info "复用已有虚拟环境: $VENV_DIR"
    fi
    uv pip install --python "$VENV_DIR/bin/python" -r "$PROJECT_DIR/requirements.txt"
else
    info "使用标准 venv 创建虚拟环境..."
    if [[ ! -d "$VENV_DIR" ]]; then
        "$PYTHON_BIN" -m venv "$VENV_DIR"
    else
        info "复用已有虚拟环境: $VENV_DIR"
    fi
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/pip" install -r "$PROJECT_DIR/requirements.txt"
fi
ok "Python 依赖安装完成！"

# 3. 准备 .env 文件
if [[ ! -f "$PROJECT_DIR/.env" ]]; then
    cp "$PROJECT_DIR/.env.example" "$PROJECT_DIR/.env"
    ok "已自动生成 .env（复制自 .env.example），请打开修改 VLLM_API_KEY 等参数。"
else
    info "检测到已存在 .env 文件，跳过覆盖。"
fi

# 4. 检查 Modal 登录状态
echo ""
info "检查 Modal CLI 登录状态..."
if [[ -f "$HOME/.modal.toml" ]]; then
    ok "检测到 ~/.modal.toml，Modal 似乎已登录（如更换账号可重新执行 modal setup）。"
else
    warn "尚未检测到 Modal 认证信息（~/.modal.toml 不存在）。"
    echo "请激活环境后运行 'modal setup' 在浏览器中完成登录授权。"
fi

# 5. 输出下一步操作指南
echo ""
echo "============================================================"
echo -e "${GREEN}环境配置完成！接下来的演示步骤：${NC}"
echo "============================================================"
echo "1) 激活虚拟环境："
echo "   source .venv/bin/activate"
echo ""
echo "2) 如未登录 Modal，先完成授权（会弹出浏览器）："
echo "   modal setup"
echo ""
echo "3) 编辑 .env，至少修改 VLLM_API_KEY（防止公网接口被白嫖）："
echo "   nano .env   # 或用 VS Code / Cursor 打开"
echo ""
echo "4) 【省钱技巧】先用纯 CPU 容器把模型下载到 Modal Volume（不花 GPU 钱）："
echo "   modal run modal_app/download_model.py"
echo ""
echo "5) 启动 L4 GPU 推理服务（长期部署用 deploy；临时调试用 serve）："
echo "   modal deploy modal_app/vllm_server.py"
echo "   -> 将终端输出的 https://xxx.modal.run 加上 /v1 填入 .env 的 MODAL_API_BASE_URL"
echo ""
echo "6) 测试接口并启动本地开源 AI 聊天机器人前端："
echo "   python scripts/test_api.py"
echo "   ./start_chat.sh"
echo "============================================================"
