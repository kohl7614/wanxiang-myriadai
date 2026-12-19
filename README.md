# Multimodal Model Service

[![CI](https://github.com/kohl7614/multimodal-model-service/actions/workflows/ci.yml/badge.svg)](https://github.com/kohl7614/multimodal-model-service/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

一个基于深度学习与预训练模型的多模态 AI 平台，提供 **听、说、看、思、译** 五类能力：

- **说**：Kokoro-82M 中文文本转语音
- **听**：Whisper large-v3-turbo 语音转文本、pyannote 说话人分割
- **看**：Qwen3-VL-2B 图片文字提取（OCR）
- **思**：Qwen3-VL-2B 对话与会议总结
- **译**：Qwen3-VL-2B 中英互译

后端使用 FastAPI，前端是一个零依赖的单页面。模型全部离线加载，适合部署在自带 GPU 的服务器上。

## 功能

| 模块 | 接口 | 能力 |
|---|---|---|
| 对话 | `POST /chat/generate`、`POST /chat/stream`、`POST /chat/cancel` | 非流式 / SSE 流式生成、按 session 取消 |
| ASR | `POST /asr/transcribe`、`POST /asr/transcribe_with_speakers` | 整段转写；说话人分割 + 逐段转写 |
| 说话人分割 | `POST /diarization/analyze` | 返回说话人、起止时间 |
| 会议总结 | `POST /meeting/summarize` | 分割 → 逐段 ASR → 结构化会议纪要 |
| TTS | `POST /tts/generate`、`GET /tts/download/{filename}` | 中文语音合成并下载 wav |
| OCR | `POST /ocr/extract` | 图片文字提取 |
| 翻译 | `POST /translate/text` | 中英互译 |
| 健康检查 | `GET /healthz`、`GET /readyz` | 存活检查；四个模型都加载完成才 ready |

接口文档：`/docs`。前端页面：`/`（重定向到 `/static/myriad-ai.html`）。

## 模型清单

| 能力 | 模型 | 用途 | 大小（约） |
|---|---|---|---|
| TTS | `hexgrad/Kokoro-82M` | 中文文本转语音 | 363 MB |
| ASR | `openai/whisper-large-v3-turbo` | 语音识别 | 1.62 GB |
| Diarization | `pyannote/speaker-diarization-3.0` | 说话人分割 | 14 MB（另需其依赖模型） |
| Chat / OCR / Summary / Translate | `Qwen/Qwen3-VL-2B-Instruct` | 多模态理解、生成、翻译 | 4.27 GB |

模型以 Hugging Face 缓存目录结构放在本地磁盘上，不在本仓库中：

```
<MODEL_DIR>/models--<org>--<name>/snapshots/<commit-hash>/...
```

`config.py` 会按这个结构查找最新 snapshot，并将 `HF_HUB_OFFLINE` 强制设为 1，因此运行时不会访问网络。

## 技术栈

- Python 3.11
- PyTorch 2.6、Transformers（Qwen3-VL、Whisper、pyannote）
- Kokoro-82M、soundfile、FFmpeg
- FastAPI + Uvicorn
- Pydantic
- 原生 HTML / CSS / JavaScript 前端

## 架构

```
浏览器（static/myriad-ai.html）
        │ HTTP / SSE
        ▼
main.py（FastAPI，lifespan 预加载、CORS、统一异常）
        │
        ├─ routers/      HTTP 入参与文件上传、响应组装
        ├─ services/     业务编排与模型单例
        │    ├─ qwen_service         Qwen3-VL（对话 / OCR / 翻译 / 总结共用）
        │    ├─ chat_service         构造 messages
        │    ├─ asr_service          Whisper 推理、长音频切段
        │    ├─ diarization_service  pyannote 推理
        │    ├─ tts_service          Kokoro 合成与音频拼接
        │    ├─ ocr_service          图片预处理与结果清理
        │    ├─ translate_service    翻译后处理
        │    └─ summary_service      逐字稿拼接与 JSON 解析
        └─ config.py     环境变量、模型路径、设备与精度
```

### 模型加载

- `main.py` 的 lifespan 根据 `EAGER_LOAD` 决定是否在启动时一次性加载四个模型。
- 本地默认懒加载，首次请求时加载对应模型；服务器默认全部预加载并常驻显存。
- 每个模型服务使用线程锁保证并发下的单例初始化。
- 推理调用通过 `asyncio.to_thread` 放进线程池，不阻塞 FastAPI 事件循环。
- 模型一旦加载就常驻，代码里没有 LRU/卸载路径；`/healthz` 只代表进程存活，`/readyz` 才检查四个模型是否都已加载。

### 音频链路

- 上传音频先落盘；不是 wav / flac / ogg 的格式以及视频文件，使用 FFmpeg 转成 16kHz 单声道 wav。
- Whisper 一次推理超过 30 秒容易不稳定，`asr_service` 会把长段切成不超过 29 秒的片段。
- 说话人分割也复用同一套音频预处理，不再单独维护另一条上传/转码路径。
- 说话人分割先合并相邻同说话人片段（间隔小于 0.5 秒），再按 29 秒上限切开，然后逐段转写。
- Whisper 配置了温度回退和压缩比 / 静音 / 置信度阈值，用于抑制长音频幻觉。

### Qwen 服务

- 读取文本与图片共用同一个 Qwen3-VL-2B 实例，并限制视觉 token 范围（512–2048 个 28×28 patch）。
- 流式生成使用 `TextIteratorStreamer`；取消通过每个 session 的 `threading.Event` 打断 `model.generate()`。
- 生成串行化（`_gen_lock`），避免多个请求同时占用显存。

### OCR

- 小图先放大约 1800px，长宽比超过 3:1 的图片补白。
- 输出会清理模型偶发的坐标文本、前缀和多余空行；如果模型仍然只输出坐标，会返回明确的失败提示。

### 会议总结

- 先做说话人分割和逐段 ASR，得到 `[{speaker, start, end, text}]`。
- 将说话人列表与逐字稿交给 Qwen，要求输出固定 JSON 结构。
- 解析失败时返回原始文本与错误信息，而不是抛异常。

## 目录结构

```
multimodal-model-service/
├── main.py                    # FastAPI 入口、lifespan、静态页面
├── config.py                  # 环境变量与模型路径
├── prompts.py                 # 对话、OCR、翻译、会议总结 Prompt
├── requirements.txt           # CPU 依赖
├── requirements-gpu.txt       # GPU 依赖
├── .env.example               # PROFILE / HF_TOKEN
├── .env.local.example         # 本地 CPU / 懒加载配置
├── .env.server.example        # GPU 服务器配置
├── routers/                   # API 路由
├── services/                  # 模型与业务服务
├── static/myriad-ai.html      # 单页面前端
└── outputs/                   # 运行时 wav 等输出
```

## 快速开始

```bash
git clone https://github.com/kohl7614/multimodal-model-service.git
cd multimodal-model-service
```

### 1. 环境准备

- Python 3.11
- FFmpeg（处理 mp3 / mp4 等非原生音频格式时需要）
- CPU 模式建议 4 核、16GB 内存、30GB 可用磁盘；GPU 模式需要支持 CUDA 的显卡

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # GPU 机器改用 requirements-gpu.txt
```

### 2. 准备模型

模型文件体积较大，仓库不包含它们。可以把模型包解压到项目目录下的 `MyraidAI-model/`，或者用 Hugging Face CLI 下载到同一目录：

```bash
pip install huggingface_hub
export HF_TOKEN=hf_xxx   # pyannote 门控模型需要先接受模型协议并填写 token

huggingface-cli download hexgrad/Kokoro-82M --cache-dir ./MyraidAI-model
huggingface-cli download openai/whisper-large-v3-turbo --cache-dir ./MyraidAI-model
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct --cache-dir ./MyraidAI-model
huggingface-cli download pyannote/speaker-diarization-3.0 --cache-dir ./MyraidAI-model
```

使用 pyannote 时还需要它的 segmentation / speaker embedding 依赖模型（同样放到 `MyraidAI-model` 的 HF 缓存结构中）；可以按 pyannote 官方说明下载，或使用已经准备好的完整模型缓存。

### 3. 配置环境变量

```bash
cp .env.example .env
cp .env.local.example .env.local
```

- 本地运行：`.env` 中设置 `PROFILE=local`，在 `.env.local` 里把 `MODEL_DIR` 改为本地模型目录。
- GPU 服务器：在 `.env` 中设置 `PROFILE=server`（或 `export PROFILE=server`），复制 `.env.server.example` 为 `.env.server`，按服务器路径修改 `MODEL_DIR`。
- 如果使用本地缓存的 pyannote 模型，可以不填 `HF_TOKEN`；首次联网拉取时需要填写。
- 本地默认懒加载、CPU、float32；服务器默认启动即加载、GPU、float16。

### 4. 启动

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

打开 [http://127.0.0.1:8000/](http://127.0.0.1:8000/) 会跳转到前端页面；也可以在页面右上角配置后端地址。首次加载某个模型会比较慢，加载完成后后续请求会复用已加载的模型。

> 当前服务没有内置鉴权，默认面向内网 / 本地使用。如果要暴露到公网，请在前面加 API 网关、登录鉴权或反向代理的访问控制。

## API 示例

### 对话

```bash
curl -X POST http://127.0.0.1:8000/chat/generate \
  -H "Content-Type: application/json" \
  -d '{"message": "用三句话介绍一下多模态模型"}'
```

流式：

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "写一段关于秋天的话"}'
```

取消某个 session：

```bash
curl -X POST http://127.0.0.1:8000/chat/cancel \
  -H "Content-Type: application/json" \
  -d '{"session_id": "上一步返回的 session_id"}'
```

### 翻译

```bash
curl -X POST http://127.0.0.1:8000/translate/text \
  -H "Content-Type: application/json" \
  -d '{"text":"今天天气很好","source_lang":"zh","target_lang":"en"}'
```

### TTS

```bash
curl -X POST http://127.0.0.1:8000/tts/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"你好，欢迎使用多模态模型服务。"}'
# 返回的 file_url 再 GET 下载
```

### 音频 / OCR / 会议

```bash
curl -X POST http://127.0.0.1:8000/asr/transcribe \
  -F "file=@meeting.wav" -F "language=zh"

curl -X POST http://127.0.0.1:8000/ocr/extract \
  -F "file=@document.png"

curl -X POST http://127.0.0.1:8000/meeting/summarize \
  -F "file=@meeting.wav" -F "language=zh"
```

## 实现说明

- 对话历史由客户端在 `history` 字段中传入，服务端不持久化会话；取消控制保存在当前进程内存中。
- CORS 默认 `allow_origins=["*"]`；公网部署前请按上文说明加网关鉴权和访问控制。
- 文件上传接口没有应用层大小上限（仅部分文本接口有字符数上限和格式白名单）；生产部署应在反向代理/网关限制请求体大小。
- TTS 输出文件会留在 `outputs/`，生产环境应定期清理或增加过期回收。
- 服务按单进程设计：每个进程都会各自加载一份模型。GPU 服务器建议一个 GPU 运行一个 worker，避免显存重复占用和互相抢占。
- 翻译只支持中文与英文互译；OCR 的图片格式与音频格式白名单在 `config.py` 中维护。

## 测试

```bash
pytest -q tests/test_chat_schema.py
```

当前 CI 只运行这组对话请求 schema 测试；模型推理需要额外的权重和硬件，未纳入 CI。

## License

MIT License. 见 [LICENSE](LICENSE)。
