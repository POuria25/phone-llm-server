# phone-llm-server

Run a local LLM — chat models plus retrieval-augmented generation (RAG) over your own notes — entirely on an old Android phone. No cloud API, no subscription, no laptop GPU: just a phone that would otherwise be sitting in a drawer, Termux, and [llama.cpp](https://github.com/ggml-org/llama.cpp).

## Why

Running an LLM usually means either paying for API access or having a machine with a decent GPU and a lot of RAM. Neither is required: a several-years-old mid-range phone has enough CPU and RAM to run small (350M–1.2B parameter) quantized models at a few tokens per second — slow by cloud standards, fully private, and free. This project turns that phone into a small Wi-Fi-reachable LLM server, with a web chat UI, SSH access for management, and a RAG layer so it can answer questions grounded in your own text notes.

Built and tested on a **Samsung Galaxy A6+** (Android 10, Snapdragon 450, Adreno 506, 32-bit `armeabi-v7a` userspace) — one of the more constrained devices you could run this on. If it works here, it'll work on most Android phones from the last decade.

## What's in here

- **`models.sh`** — the only script you need. Downloads and checksum-verifies models, builds `llama-server` with the right flags for Android, and runs everything: the chat server, the web UIs, and RAG indexing/querying.
- **`rag.py`** — a small, dependency-free (Python stdlib only) helper that chunks your `.txt`/`.md` notes, embeds them, and retrieves relevant chunks for a question before sending it to the chat model.
- **`rag_web.py`** — a second, minimal browser chat page with a model dropdown *and* a "use my notes" toggle, for asking RAG-grounded questions without SSH.

## Features

- **Five small chat models**, pre-configured and checksum-verified: `LFM2.5-350M`, `SmolLM2-360M-Instruct`, `Qwen3.5-0.8B`, `LFM2.5-1.2B-Instruct`, `Qwen2.5-Coder-0.5B-Instruct` (all Q4/Q8 quantized GGUF).
- **A model-switcher web UI** — llama.cpp's own chat interface, with a dropdown to switch between all installed models from the browser (only one stays loaded in RAM at a time).
- **SSH access** (via Termux's `sshd`) for running commands and managing the server from a laptop.
- **RAG over your own notes** — point it at a folder of `.txt`/`.md` files, ask questions, get answers grounded in that text instead of just the model's training data. Available both over SSH (`ask`) and as its own browser page (`ragweb`) with a "use my notes" toggle.
- **Resumable, checksum-verified downloads** — a dropped connection doesn't corrupt a model file or force a full re-download.

## Quick start

On the phone, in Termux:

```sh
pkg install -y git openssh cmake ninja python
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
# copy models.sh and rag.py from this repo into ~ (e.g. via scp from your laptop)

sh models.sh setup   # one-time: builds llama-server with the model-menu feature enabled
sh models.sh get      # downloads all 5 chat models + the RAG embedding model (~2.4 GB total)
sh models.sh web      # starts the web UI + chat server on :8080, embedding server on :8081
```

Open `http://<phone-ip>:8080` in a browser on the same network, or `ssh` into the phone (Termux's `sshd`, default port 8022) to run things remotely.

### RAG

```sh
mkdir -p ~/notes                   # put your .txt/.md files here
sh models.sh rag-index ~/notes     # chunk + embed everything in that folder
sh models.sh ask "your question"   # retrieves the closest notes, asks the chat model
```

`ask`/`rag-index` start the embedding server themselves if it isn't already running; the chat model side still needs `sh models.sh web` or `sh models.sh run NAME` going (in the same or another SSH session) to actually answer.

Or skip SSH for asking questions and use the browser instead:

```sh
sh models.sh ragweb   # http://<phone-ip>:8082 - model dropdown + "use my notes" toggle
```

The ragweb page also has:

- **Chat history**, on the left — saved server-side (`~/models/ragweb_history.json`), not in the browser, so it's the same history from any device and survives a browser cache clear.
- **A file attach button** (the paperclip, next to the composer) — attaches a text file's content to *that one question* as extra context. It isn't added to your indexed notes; it's a one-shot attachment, cleared again once you send.
- **Token/time metrics** under each reply (e.g. `212+114 tok · 1.8s`) — prompt+completion tokens from the chat server's own count, and wall-clock time for that request.
- **A "waiting" animation that says what's actually happening** — "Searching your notes…" then "Thinking…", instead of one unlabeled spinner.
- **A "search Google too?" offer under each reply** — every question searches your notes and asks the model first; once that answer's back, if web search is set up, it offers to also check Google, and only searches when you click it (nothing is sent off the phone until then). Set it up once:
  1. Get a Google Custom Search JSON API key: [console.cloud.google.com](https://console.cloud.google.com) → enable the "Custom Search API" → create an API key.
  2. Create a search engine (searches the whole web) at [programmablesearchengine.google.com](https://programmablesearchengine.google.com) and copy its search engine ID (`cx`).
  3. On the phone: `printf "YOUR_API_KEY\nYOUR_CX_ID\n" > ~/google_search.txt` (two lines, key then id).
  4. Restart `ragweb`. The free tier is 100 searches/day.

## Commands

| Command | What it does |
|---|---|
| `sh models.sh get` | Download + checksum-verify all models |
| `sh models.sh list` | Show what's installed |
| `sh models.sh setup` | One-time rebuild of `llama-server` with the model-menu feature |
| `sh models.sh run NAME` | Start one model directly (`lfm350`, `smollm`, `qwen`, `lfm1200`, `coder`) |
| `sh models.sh web` | Start the menu + web UI (switch models in the browser) |
| `sh models.sh ragweb` | Start the menu + a second page with a model dropdown and a RAG toggle |
| `sh models.sh rag-index FOLDER` | Embed every `.txt`/`.md` file in `FOLDER` |
| `sh models.sh ask "question" [NAME]` | Answer a question using the indexed notes |

## How it works

- **Model switching**: llama.cpp's server has a "router" mode (`--models-preset`, `--models-max 1`) that keeps only one model loaded at a time, unloading the previous one (LRU) when you pick a different one in the UI. This needs a build flag (`LLAMA_SUBPROCESS=ON`) not on by default for Android, plus `libandroid-spawn` — `setup` handles the full rebuild.
- **RAG**: a tiny embedding model ([`bert-bge-small`](https://huggingface.co/ggml-org/models/tree/main/bert-bge-small), ~67 MB) runs as a second, always-on `llama-server` process on its own port (8081), separate from the chat model on port 8080. Keeping it separate avoids forcing a model-switch delay every time you ask a question — the embedding model is small enough to sit alongside whatever chat model is loaded.
- **RAG in the browser**: llama.cpp's own web UI has no slot for an extra step like retrieval — its model list is real model files it loads directly. `rag_web.py` is a small separate page (its own port) that does the retrieval step itself (reusing `rag.py`) before forwarding to the same chat server, so it needs no changes to llama.cpp itself.
- **Dense content and the embedding model's token limit**: chunks are sized by character count, not real tokenization (no tokenizer library, to keep `rag.py` dependency-free) — safe for prose, but hex dumps/disassembly/tables can tokenize far denser. If a chunk still overflows the embedding model's 512-token ceiling despite the safety margin, indexing splits and retries automatically, skipping (with a clear message, not silently) only the rare piece that's too dense even alone.
- **Downloads**: every model is pinned to an exact SHA-256 checksum, verified before (and after) use; partial downloads resume instead of restarting.

## Hardware limitations (read before filing an issue)

- **No GPU acceleration.** llama.cpp's Android Vulkan backend only targets 64-bit (`arm64-v8a`) builds; this phone's userspace is 32-bit `armeabi-v7a`. The OpenCL backend's Adreno support starts at Adreno 750 (Snapdragon 8 Gen 3+) — several generations newer than this phone's Adreno 506. Everything here runs on CPU only.
- **Context window is small and fixed per model load.** The server reserves RAM for the full context ceiling (`-c`/`--ctx-size`) at load time regardless of how much you actually use, so it can't just be set arbitrarily high on a RAM-constrained phone — and a model's own trained effective range has a ceiling of its own beyond config.
- **On-device fine-tuning is not practical.** llama.cpp's training example is explicitly WIP, requires FP32 (not quantized) models, and its own 1B-parameter test case needed 24 GB of RAM to run. Not supported by this project; not realistic on this class of hardware.

## License

MIT — do whatever you want with it.
