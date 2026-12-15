# Modal 远程 L4 算力 + 本地开源 AI 聊天前端

本项目演示如何高效利用 **Modal 免费账号每月 $30 算力额度**，在云端 **NVIDIA L4 (24GB 显存)** 上按秒计费部署 Google 2026 年重磅开源模型 **Gemma 4**（`vLLM` OpenAI 兼容 API），并在**本地电脑**通过开源 AI 聊天机器人前端流畅对话。

同时项目也内置了 **进阶方案 1（`Qwen/Qwen4-35B-A3B-FP8`）** 的专用服务端脚本与切换指南，方便你在同一套前端下按需切换体验最新 Qwen4！

- **无人对话时自动缩容到 0（0 元计费）**
- **默认方案（L4 24GB + Gemma 4 12B INT4）**：约 $0.80/小时，$30 免费额度可累计实际推理 **~37 小时**
- **进阶方案（A100-80GB / L40S + Qwen4-35B-A3B-FP8）**：约 $1.95~$2.50/小时，$30 可跑 **12~15 小时**（按秒计费，短时体验 10 分钟仅约 $0.35~$0.42）
- 内置 **零 Docker 开箱即用的本地开源聊天前端**（支持流式输出、Markdown 代码高亮、**Gemma 4 / Qwen4 深度思考折叠**、实时 TTFT / tokens/s 速度显示）
- 同时提供 **Open WebUI 一键 Docker Compose 配置**，以及 Cherry Studio / Chatbox 接入指南

---

## 一、架构一览

```text
[本地浏览器]  ──►  [本地 FastAPI 代理 / Open WebUI]  ──(HTTPS + Bearer Key)──►  [Modal 云端 GPU + vLLM]
                                                                                     │
                                                                                     ▼
                                                                             [Modal Volume: hf-cache]
                                                                           （纯 CPU 预下载，省 GPU 钱）
```

---

## 二、常见疑问：L4 (24GB) 能跑 `Qwen4-35B-A3B` 吗？为什么默认推荐 Gemma 4？

### 1. 为什么单张 L4 跑不动原生 `Qwen/Qwen4-35B-A3B`？

很多同学看到 `A3B`（每次推理仅激活 3B 参数）以为小显存就能跑，这是 **MoE（混合专家）模型最常见的误区**：

- **激活参数（3B）决定计算速度，总参数决定显存占用！**
- `Qwen/Qwen4-35B-A3B`（2026 年 12 月发布）不仅有 **35B 总参数**，还带有约 **20.5GB 的 N-gram 嵌入表（Engram Table）** 与 2B MTP 模块：
  - 原生 **BF16**：约需 **88GB+ 显存**
  - 官方 **FP8**：权重约 **~40GB 显存** + N-gram 嵌入表约 **20.5GB**（可卸载到宿主机内存）
- 单张 **NVIDIA L4 只有 24GB 显存**，用 `vLLM` 直接加载会立刻 **OOM（显存溢出）**。
- 如果你想用 Modal 跑 `Qwen/Qwen4-35B-A3B-FP8`，请直接看本文 **[第五节：进阶方案 1（A100-80GB / L40S 跑 Qwen4-35B-A3B-FP8）](#五进阶方案-1升级-a100-80gb--l40s-运行最新-qwen4-35b-a3b-fp8)**。

### 2. L4 (24GB) 推荐的新款热门模型（默认已配好 Gemma 4）

| 模型仓库 ID (`MODEL_NAME`) | 显存占用 | 上下文建议 (`MAX_MODEL_LEN`) | 特点与适用场景 |
| :--- | :--- | :--- | :--- |
| **`cyankiwi/gemma-4-12B-it-qat-AWQ-INT4`**（**默认**） | ~9GB | `32768` | **Google Gemma 4 12B 官方 QAT 4-bit 量化版**，Apache 2.0 开源、**免申请 HF Gated 协议**、原生深度思考 + 工具调用、L4 显存极充裕且推理飞快 |
| **`google/gemma-4-E4B-it`** | BF16 ~9GB | `32768` | Google Gemma 4 官方轻量边缘多模态版，极速冷启动（需先在 HF 网页点同意协议并在 `.env` 填 `HF_TOKEN`） |
| **`bg-digitalservices/Gemma-4-26B-A4B-it-NVFP4`** | ~16.5GB | `8192` ~ `16384` | Gemma 4 26B MoE（4B 激活）4-bit 压缩版，在 L4 上体验 MoE 架构 |

---

## 三、项目目录结构

```text
modal_local/
├── .env.example                    # 环境变量模板（含方案 2 默认配置 + 方案 1 进阶配置）
├── requirements.txt                # 本地 Python 依赖
├── setup_env.sh                    # 一键配置本地 Python 虚拟环境脚本
├── start_chat.sh                   # 一键启动本地开源聊天前端脚本
├── modal_app/
│   ├── download_model.py           # 【省钱技巧】纯 CPU 容器预下载权重到 Modal Volume
│   ├── vllm_server.py              # 【默认方案】L4 GPU + vLLM (>=0.19) 跑 Google Gemma 4
│   └── vllm_qwen4_server.py        # 【进阶方案 1】A100-80GB / L40S + 官方 qwen4 镜像跑 Qwen4-35B-A3B-FP8
├── scripts/
│   └── test_api.py                 # 终端连通性 + 首字延迟 (TTFT) + 吞吐测速脚本
├── frontend/
│   ├── server.py                   # 本地 FastAPI 安全代理（隐藏 Key、无 CORS、长超时）
│   └── static/index.html           # 现代开源风格聊天前端（流式、思考折叠、实时测速）
└── docker-compose.open-webui.yml   # 备选：一键拉起 Open WebUI 对接 Modal
```

---

## 四、默认方案部署步骤（L4 24GB + Google Gemma 4 12B INT4）

### 运行环境要求

- **操作系统（`.sh` 一键脚本）**：支持 **macOS**（Apple Silicon / Intel）、**Linux**（Ubuntu / Debian / CentOS / Arch 等）及 **Windows WSL2**。
  - *Ubuntu / Debian 精简环境若未安装 `uv`，使用标准 `venv` 前可能需要先执行 `sudo apt install python3-venv`。*
  - *原生 Windows（PowerShell / CMD）不支持直接执行 `.sh` 脚本，建议使用 WSL2，或手动执行 `python -m venv .venv`、`.venv\Scripts\activate`、`pip install -r requirements.txt` 后运行 Python 脚本（所有 Python 代码本身跨平台）。*
- **Python 版本**：`Python 3.10` 及以上（推荐 `3.11` / `3.12`，如已安装 `uv` 脚本会自动调用加速）。
- **Modal 账号**：免费注册即可获得每月 $30 算力额度（[modal.com](https://modal.com)）。

### 第 1 步：克隆项目并初始化本地 Python 环境

```bash
git clone git@github.com:baipiaoshe/modal_local.git
cd modal_local

# 一键创建 .venv、安装依赖并自动生成 .env
chmod +x setup_env.sh start_chat.sh
./setup_env.sh

# 激活虚拟环境
source .venv/bin/activate
```

### 第 2 步：登录 Modal 账号

```bash
modal setup
```
会自动打开浏览器授权，完成后认证信息保存在 `~/.modal.toml`。

> **网络提示**：国内网络环境使用 `modal setup` / `modal run` / `modal deploy` 时，**务必开启代理客户端的 TUN 模式（虚拟网卡全局接管）**。仅靠普通系统代理或 `HTTP_PROXY` 环境变量，Modal CLI 的 gRPC 连接通常会连不通或超时。

### 第 3 步：填写 `.env` 配置

打开 `.env`（由 `setup_env.sh` 自动从 `.env.example` 复制），**部署前至少修改 `VLLM_API_KEY`**：

```dotenv
MODAL_APP_NAME=gemma4-l4-demo
MODAL_GPU=L4
MODEL_NAME=cyankiwi/gemma-4-12B-it-qat-AWQ-INT4
SERVED_MODEL_NAME=gemma-4-12b
REASONING_PARSER=gemma4
TOOL_CALL_PARSER=gemma4
VLLM_API_KEY=sk-换成你自己的复杂随机密钥
SCALEDOWN_WINDOW=180
```

### 第 4 步：【省钱关键】用纯 CPU 容器把模型预下载到 Modal Volume

```bash
modal run modal_app/download_model.py
```
- 模型会下载并持久化到 Modal 的 `hf-cache` Volume 中，全程不占 GPU，花费不到 1 美分。

### 第 5 步：部署 L4 GPU 推理服务到 Modal

- **正式部署（推荐，无人用自动缩容到 0，生成固定 URL）**：
  ```bash
  modal deploy modal_app/vllm_server.py
  ```
- **或临时调试模式（终端实时看日志，Ctrl+C 即停）**：
  ```bash
  modal serve modal_app/vllm_server.py
  ```

终端会输出类似下面的部署结果，请复制 **`Created Function serve` 下方以 `.modal.run` 结尾** 的那条链接：
```text
✓ Created objects.
├── ✓ Uploaded .../modal_app/vllm_server.py
└── ✓ Created Function serve
    └── https://xxxx--gemma4-l4-demo-serve.us-east.modal.run (unauthenticated)
✓ App deployed in 151.883s! 🎉
```

把该地址 **末尾加上 `/v1`** 填回本地 `.env` 的 `MODAL_API_BASE_URL`（**注意：不要误填成 `https://modal.com/apps/...` 控制台管理页面链接**）：
```dotenv
MODAL_API_BASE_URL=https://xxxx--gemma4-l4-demo-serve.us-east.modal.run/v1
```
*(终端显示的 `(unauthenticated)` 指 Modal 网关本身未加鉴权，实际接口访问已由我们在 `.env` 中设置的 `VLLM_API_KEY` 保护。)*

### 第 6 步：命令行验证接口与测速（可选但推荐）

```bash
python scripts/test_api.py
```
首次请求会唤醒 L4 容器（约 40~120 秒），完成后会打印流式输出、Gemma 4 思考过程、首字延迟（TTFT）和生成速度（tokens/s）。

### 第 7 步：启动本地开源 AI 聊天机器人前端

#### 方式 A：使用本项目内置轻量开源前端（零 Docker，开箱即用）

```bash
./start_chat.sh
```
浏览器打开：**http://127.0.0.1:7860**

支持功能：
- 顶部实时显示 Modal GPU 在线/休眠状态 + 一键唤醒按钮
- **Gemma 4 / Qwen4 深度思考过程自动折叠展示**（侧边栏可一键开关思考模式）
- 每条回复下方展示 **首字延迟 TTFT / 生成速度 tokens/s / 总耗时**
- 本地 FastAPI 代理转发，**API Key 绝不暴露在前端页面**

#### 方式 B：使用知名开源前端 Open WebUI（需已安装 Docker）

```bash
docker compose -f docker-compose.open-webui.yml up -d
```
浏览器打开：**http://localhost:3000**（已自动读取 `.env` 中的 `MODAL_API_BASE_URL` 和 `VLLM_API_KEY`）。

#### 方式 C：接入 Cherry Studio / Chatbox / LobeChat 等任意客户端

在客户端新建 **OpenAI 兼容渠道**，填入以下三项即可：
- **API Base URL**：`.env` 中的 `MODAL_API_BASE_URL`（以 `/v1` 结尾）
- **API Key**：`.env` 中的 `VLLM_API_KEY`
- **模型 ID**：`.env` 中的 `SERVED_MODEL_NAME`（默认 `gemma-4-12b`）

---

## 五、进阶方案 1：升级 `A100-80GB` / `L40S` 运行最新 `Qwen4-35B-A3B-FP8`

如果你想体验 2026 年 12 月发布的 **`Qwen/Qwen4-35B-A3B-FP8`**（原生 100 万上下文 MoE），项目已经内置了专用的 `modal_app/vllm_qwen4_server.py`，**无需改代码，只需 3 步切换**：

### 算力成本与显卡选型参考（$30 免费月额度）

| 显卡 (`QWEN4_GPU`) | 显存 | 参考单价 | $30 可跑时长 | 适用说明 |
| :--- | :--- | :--- | :--- | :--- |
| **`A100-80GB`**（推荐） | 80 GB | ~$2.50 / 小时 | **~12 小时** | 权重占 ~40GB，**剩余 40GB 给 KV Cache，最稳不 OOM**；短时体验 10 分钟仅约 $0.42 |
| **`L40S`** | 48 GB | ~$1.95 / 小时 | **~15 小时** | 权重占 ~40GB，仅余 ~8GB 给 KV Cache，务必把 `QWEN4_MAX_MODEL_LEN` 限制在 `8192`~`16384` |

*(脚本已自动向 Modal 申请 `memory=65536` 即 **64GB 宿主机内存**，并开启 `--engram-config.cpu_offload true`，把 20.5GB N-gram 嵌入表卸载到主存。)*

### 切换步骤

1. **用纯 CPU 容器预下载 `Qwen4-35B-A3B-FP8`（约 60GB，务必先下载避免白烧 A100 费用）**：
   ```bash
   modal run modal_app/download_model.py --model-name Qwen/Qwen4-35B-A3B-FP8
   ```

2. **确认 `.env` 底部的方案 1 参数并部署专用 Qwen4 服务**：
   ```dotenv
   QWEN4_APP_NAME=qwen4-35b-demo
   QWEN4_GPU=A100-80GB            # 预算更紧可改 L40S，同时把下方 MAX_MODEL_LEN 改小到 8192
   QWEN4_MODEL_NAME=Qwen/Qwen4-35B-A3B-FP8
   QWEN4_SERVED_MODEL_NAME=qwen4-35b-a3b
   QWEN4_MAX_MODEL_LEN=32768
   ```
   执行部署（会自动拉取官方 Day-0 镜像 `vllm/vllm-openai:qwen4`）：
   ```bash
   modal deploy modal_app/vllm_qwen4_server.py
   ```

3. **更新 `.env` 中的前端连接地址与模型名，无缝复用同一套本地前端**：
   ```dotenv
   MODAL_API_BASE_URL=https://你的workspace--qwen4-35b-demo-serve.modal.run/v1
   SERVED_MODEL_NAME=qwen4-35b-a3b
   MODAL_GPU=A100-80GB
   ```
   然后直接运行 `python scripts/test_api.py` 或 `./start_chat.sh` 即可体验 Qwen4-35B-A3B！演示完毕记得停掉服务节省额度：
   ```bash
   modal app stop qwen4-35b-demo
   ```

---

## 六、本地接 Modal 的核心注意事项

1. **冷启动时间与客户端超时（最容易踩坑）**
   - Modal 在空闲超过 `SCALEDOWN_WINDOW` 后会缩容到 0；下次请求需要重新拉起容器并把权重加载到显存，通常耗时 **40~120 秒**（Qwen4-35B 约 60~150 秒）。
   - 很多第三方前端默认 HTTP 超时只有 30 秒，会导致首次对话直接报 Timeout！请务必把客户端超时调大到 **180~300 秒**（本项目内置前端已默认设为 300 秒），或发消息前先点一下「检测 / 唤醒云端 GPU」。
2. **一定要设置 `VLLM_API_KEY` 保护公网接口**
   - `modal deploy` 生成的 `.modal.run` 地址是**公网可访问**的。如果不设 `--api-key`，一旦地址泄露，任何人都可以直接调用你的接口并消耗你的免费额度。
   - 不再使用时建议及时停止服务（`modal app stop gemma4-l4-demo`）或定期轮换密钥。
3. **绝对不要用 GPU 容器下载权重**
   - 先跑 `modal run modal_app/download_model.py`（纯 CPU），再跑 `vllm_server.py` / `vllm_qwen4_server.py`，可以省下大量无谓的 GPU 计费，并避免下载期间 `startup_timeout` 超时。
4. **Gemma 4 官方仓库的 Gated 权限说明**
   - 本项目默认使用的 `cyankiwi/gemma-4-12B-it-qat-AWQ-INT4` 为 Apache 2.0 社区封装量化版，**无需填写 `HF_TOKEN` 即可直接下载**。
   - 如果你改用 `google/gemma-4-*` 官方仓库，必须先登录 Hugging Face 在对应模型页点击同意协议，并把 Token 填入 `.env` 的 `HF_TOKEN`。
5. **合理控制 `SCALEDOWN_WINDOW` 守住 $30 免费额度**
   - 持续对话时建议设为 `180`~`300` 秒（减少频繁休眠带来的冷启动等待）；低频测试场景设为 `60` 秒即可。
   - 记得在 Modal Dashboard -> Billing 页面查看实时消费，定期检查活跃 App。
6. **不要把 `.env` 提交到 GitHub**
   - 本仓库 `.gitignore` 已忽略 `.env`，请永远只把参数模板写在 `.env.example` 里。
7. **本地网络与代理（重要避坑：必须开启 TUN 模式）**
   - Modal 服务部署在海外机房（美国为主），且 `modal` CLI 底层使用 **gRPC 长连接**与云端通信。
   - 国内网络环境下，仅设置系统代理或终端 `HTTP_PROXY` / `HTTPS_PROXY` 往往仍会连不通或卡死，**务必在代理客户端中开启 TUN 模式（虚拟网卡模式）**，让终端和本地前端的流量稳定走代理通道。
8. **不要把 Modal 控制台 URL 当成 API 地址**
   - `modal deploy` 会输出控制台链接（`https://modal.com/apps/...`）和函数接口链接（`Created Function serve` 下方的 `https://...modal.run`）。
   - `.env` 的 `MODAL_API_BASE_URL` 必须填 **`https://...modal.run/v1`**（可能包含区域子域名如 `.us-east.modal.run`），填控制台链接会返回 HTML 页面导致 OpenAI SDK 解析报错。

---

## 七、常用运维与手动停止命令速查

### 1. 手动停止云端与本地服务

```bash
# 停止并彻底下线 Modal 云端默认服务（Gemma 4）
modal app stop gemma4-l4-demo

# 如部署了方案 1（Qwen4），停止 Qwen4 服务
modal app stop qwen4-35b-demo

# 确认已停止（Tasks 为 0 或不再出现在 deployed 列表）
modal app list

# 停止本地 Open WebUI Docker 容器（如使用了方式 B）
docker compose -f docker-compose.open-webui.yml down
```
- **本地内置聊天前端（`./start_chat.sh`）**：在运行终端按 `Ctrl + C` 即可退出。
- **网页端停止**：也可进入 Modal Dashboard 对应 App 页面，点击右上角 **Stop app**。
- **自动缩容说明**：即使不手动 `stop`，超过 `.env` 中 `SCALEDOWN_WINDOW`（默认 180 秒）无新请求时，GPU 容器也会自动缩容到 `Tasks: 0` 停止计费；执行 `modal app stop` 会进一步下线公网 URL，避免被外部继续触发启动。

### 2. 日志排查与缓存查看

```bash
# 查看最近 100 条云端 vLLM 容器日志（排查 OOM 或冷启动进度）
modal app logs gemma4-l4-demo --timestamps
# 实时滚动跟踪日志：
modal app logs gemma4-l4-demo -f
# 或查看方案 1（Qwen4）日志：
modal app logs qwen4-35b-demo --timestamps

# 查看 Volume 中已下载的模型缓存
modal volume ls hf-cache
```

## License

MIT
