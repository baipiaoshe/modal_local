# Modal 远程 L4 算力 + 本地开源 AI 聊天前端（视频教程演示项目）

本项目演示如何白嫖 / 高效利用 **Modal 免费账号每月 $30 算力额度**，在云端 **NVIDIA L4 (24GB 显存)** 上按秒计费部署开源大模型（`vLLM` OpenAI 兼容 API），并在**本地电脑**通过开源 AI 聊天机器人前端流畅对话。

- **无人对话时自动缩容到 0（0 元计费）**
- **L4 单卡约 $0.80/小时**，$30 免费额度可累计实际推理 **~37 小时**
- 内置 **零 Docker 开箱即用的本地开源聊天前端**（支持流式输出、Markdown 代码高亮、Qwen3.5 深度思考折叠、实时 TTFT / tokens/s 速度显示）
- 同时提供 **Open WebUI 一键 Docker Compose 配置**，以及 Cherry Studio / Chatbox 接入指南

---

## 一、架构一览

```text
[本地浏览器]  ──►  [本地 FastAPI 代理 / Open WebUI]  ──(HTTPS + Bearer Key)──►  [Modal 云端 L4 + vLLM]
                                                                                     │
                                                                                     ▼
                                                                             [Modal Volume: hf-cache]
                                                                           （纯 CPU 预下载，省 GPU 钱）
```

---

## 二、常见疑问：L4 (24GB) 能跑 `Qwen4-35B-A3B` 吗？推荐什么模型？

### 1. 为什么单张 L4 跑不动原生 `Qwen/Qwen4-35B-A3B`？

很多同学看到 `A3B`（每次推理仅激活 3B 参数）以为小显存就能跑，这是 **MoE（混合专家）模型最常见的误区**：

- **激活参数（3B）决定计算速度，总参数决定显存占用！**
- `Qwen/Qwen4-35B-A3B`（2026 年 12 月发布）不仅有 **35B 总参数**，还带有约 **20B 的 N-gram 嵌入表（Engram Table）** 与 2B MTP 模块：
  - 原生 **BF16**：约需 **88GB+ 显存**
  - 官方 **FP8**：权重约 **40GB** + N-gram 嵌入表约 **20.5GB** ≈ **60GB+ 显存**
- 单张 **NVIDIA L4 只有 24GB 显存**，用 `vLLM` 直接加载会立刻 **OOM（显存溢出）**。
- 如果你想体验 `Qwen4-35B-A3B`，建议把 `.env` 中的 `MODAL_GPU` 改为 `A100-80GB`（约 $2.50/小时）或 `H100`（约 $3.95/小时），或改用支持内存/SSD 卸载的 `llama.cpp` 方案。

### 2. L4 (24GB) 推荐的新款低参数模型（按需在 `.env` 一键切换）

| 模型仓库 ID (`MODEL_NAME`) | 精度 / 显存占用 | 上下文建议 (`MAX_MODEL_LEN`) | 特点与适用场景 |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3.5-9B`**（默认） | BF16 约 18GB（配合 `--language-model-only`） | `8192` ~ `16384` | **2026 新一代混合架构（Gated DeltaNet + 注意力）**，推理与代码能力强，原生支持深度思考模式 |
| **`Qwen/Qwen3.5-4B`** | BF16 约 8~9GB | `32768` | **冷启动最快、显存最富裕**，适合教程快速演示或超长上下文 |
| **`Qwen/Qwen3-8B-FP8`** | FP8 约 9~10GB | `32768` | **高性价比吞吐**，充分利用 L4 (Ada 架构) 原生 FP8 Tensor Core，生成速度更快（注：需把 `LANGUAGE_MODEL_ONLY=false`） |

---

## 三、项目目录结构

```text
modal_local/
├── .env.example                    # 环境变量模板（含详细中文注释）
├── requirements.txt                # 本地 Python 依赖
├── setup_env.sh                    # 一键配置本地 Python 虚拟环境脚本
├── start_chat.sh                   # 一键启动本地开源聊天前端脚本
├── modal_app/
│   ├── download_model.py           # 【省钱技巧】纯 CPU 容器预下载权重到 Modal Volume
│   └── vllm_server.py              # Modal L4 GPU + vLLM OpenAI 兼容服务端
├── scripts/
│   └── test_api.py                 # 终端连通性 + 首字延迟 (TTFT) + 吞吐测速脚本
├── frontend/
│   ├── server.py                   # 本地 FastAPI 安全代理（隐藏 Key、无 CORS、长超时）
│   └── static/index.html           # 现代开源风格聊天前端（流式、思考折叠、实时测速）
└── docker-compose.open-webui.yml   # 备选：一键拉起 Open WebUI 对接 Modal
```

---

## 四、保姆级部署与运行步骤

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

### 第 3 步：填写 `.env` 配置

打开 `.env`（由 `setup_env.sh` 自动从 `.env.example` 复制），**部署前至少修改 `VLLM_API_KEY`**：

```dotenv
MODAL_GPU=L4
MODEL_NAME=Qwen/Qwen3.5-9B
SERVED_MODEL_NAME=qwen3.5-9b
VLLM_API_KEY=sk-换成你自己的复杂随机密钥
SCALEDOWN_WINDOW=180
```

### 第 4 步：【省钱关键】用纯 CPU 容器把模型预下载到 Modal Volume

```bash
modal run modal_app/download_model.py
```
- 模型会下载并持久化到 Modal 的 `hf-cache` Volume 中，全程不占 GPU，花费不到 1 美分。
- 如果想切换成更轻量的 `Qwen3.5-4B`，可先改 `.env` 或执行：
  `modal run modal_app/download_model.py --model-name Qwen/Qwen3.5-4B`

### 第 5 步：部署 L4 GPU 推理服务到 Modal

- **正式部署（推荐，无人用自动缩容到 0，生成固定 URL）**：
  ```bash
  modal deploy modal_app/vllm_server.py
  ```
- **或临时调试模式（终端实时看日志，Ctrl+C 即停）**：
  ```bash
  modal serve modal_app/vllm_server.py
  ```

终端会输出类似下面的公网地址：
```text
✓ Created web function serve => https://你的workspace--qwen-l4-demo-serve.modal.run
```

把该地址 **末尾加上 `/v1`** 填回本地 `.env` 的 `MODAL_API_BASE_URL`：
```dotenv
MODAL_API_BASE_URL=https://你的workspace--qwen-l4-demo-serve.modal.run/v1
```

### 第 6 步：命令行验证接口与测速（可选但推荐）

```bash
python scripts/test_api.py
```
首次请求会唤醒 L4 容器（约 40~120 秒），完成后会打印流式输出、首字延迟（TTFT）和生成速度（tokens/s）。

### 第 7 步：启动本地开源 AI 聊天机器人前端

#### 方式 A：使用本项目内置轻量开源前端（零 Docker，推荐录屏演示）

```bash
./start_chat.sh
```
浏览器打开：**http://127.0.0.1:7860**

支持功能：
- 顶部实时显示 Modal L4 在线/休眠状态 + 一键唤醒按钮
- Qwen3.5 `<think>` 深度思考过程自动折叠展示（侧边栏可一键开关）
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
- **模型 ID**：`.env` 中的 `SERVED_MODEL_NAME`（默认 `qwen3.5-9b`）

---

## 五、本地接 Modal 的核心注意事项（视频教程避坑清单）

1. **冷启动时间与客户端超时（最容易踩坑）**
   - Modal 在空闲超过 `SCALEDOWN_WINDOW` 后会缩容到 0；下次请求需要重新拉起容器并把 18GB 权重加载到 L4 显存，通常耗时 **40~120 秒**。
   - 很多第三方前端默认 HTTP 超时只有 30 秒，会导致首次对话直接报 Timeout！请务必把客户端超时调大到 **180~300 秒**（本项目内置前端已默认设为 300 秒），或录屏前先点一下「检测 / 唤醒云端 L4」。
2. **一定要设置 `VLLM_API_KEY` 防白嫖**
   - `modal deploy` 生成的 `.modal.run` 地址是**公网可访问**的。如果不设 `--api-key`，网址一旦出现在视频画面里，任何人都可以直接调你的接口，几小时就能把你的 $30 额度刷光！
   - 录完教程后建议在 Modal 控制台把演示 App 停掉（`modal app stop qwen-l4-demo`）或轮换密钥。
3. **绝对不要用 GPU 容器下载权重**
   - 首次下载 18GB 模型可能耗时 3~5 分钟；先跑 `modal run modal_app/download_model.py`（纯 CPU），再跑 `vllm_server.py`（L4 GPU），可以省下大量无谓的 GPU 计费，并避免下载期间 `startup_timeout` 超时。
4. **合理控制 `SCALEDOWN_WINDOW` 守住 $30 免费额度**
   - 录视频时建议设为 `180`~`300` 秒（避免讲两句话容器就休眠又要冷启动）；日常自己玩设为 `60` 秒即可。
   - 记得在 Modal Dashboard -> Billing 页面查看实时消费，免费版用完 $30 会停止调用，不绑卡一般不会产生超额账单，但仍建议定期检查活跃 App。
5. **显存与 `vLLM` 版本注意事项**
   - `Qwen3.5-9B` 属于原生多模态混合架构，必须使用 **`vllm>=0.17.0`**，且在 24GB L4 上建议开启 `LANGUAGE_MODEL_ONLY=true`（省下视觉编码器显存）并将 `MAX_MODEL_LEN` 控制在 `8192`~`16384`。
   - 开启 `VLLM_FAST_BOOT=true`（`--enforce-eager`）可显著减少冷启动时间，非常适合按需 Serverless 演示；如果你追求极限吞吐且容器常驻，可改为 `false`。
6. **不要把 `.env` 提交到 GitHub**
   - 本仓库 `.gitignore` 已忽略 `.env`，请永远只把参数模板写在 `.env.example` 里。
7. **本地网络与代理**
   - Modal 服务部署在海外机房（美国为主）。如果本地直连 `.modal.run` 较慢或超时，请在运行 `modal` 命令和 `./start_chat.sh` 的终端配置好 `HTTP_PROXY` / `HTTPS_PROXY`。

---

## 六、常用运维命令速查

```bash
# 查看正在运行/已部署的 Modal App
modal app list

# 实时查看云端 vLLM 容器日志（排查 OOM 或启动进度超好用）
modal app logs qwen-l4-demo

# 查看 Volume 中已下载的模型缓存
modal volume ls hf-cache

# 停止并下线演示服务（录完教程防扣费）
modal app stop qwen-l4-demo
```

## License

MIT
