#!/data/data/com.termux/files/usr/bin/sh
# Phone models for llama.cpp in Termux
#   sh models.sh get          download and check all models
#   sh models.sh list         show what is installed
#   sh models.sh run NAME     start one model: lfm350, smollm, qwen, lfm1200, coder
#   sh models.sh setup        run once: rebuild the server with the model menu
#   sh models.sh web          start all models, choose one in the web page
#   sh models.sh rag-index FOLDER     read your .txt/.md notes for RAG
#   sh models.sh ask "question" [NAME]   ask using those notes (NAME picks the model)
#   sh models.sh ragweb       web page with a model picker AND a "use my notes" toggle

DIR="$HOME/models"
HF="https://huggingface.co"
SRC="$HOME/llama.cpp"
SERVER="$SRC/build/bin/llama-server"
PRESET="$DIR/models.ini"
UI_VERSION=b12805   # web page version that matches this llama.cpp copy
KEY="$HOME/key.txt"
GOOGLE_KEY="$HOME/google_search.txt"   # optional: ragweb's web-search toggle, see README
CACHE=256   # MB limit for saved chat memory (the default, 8192, is too big for a phone)
ALL="lfm350 smollm qwen lfm1200 coder"
RAGPY="$HOME/rag.py"
RAGWEBPY="$HOME/rag_web.py"
RAGWEB_PORT=8082

# The small model that turns text into vectors for RAG. Kept running on its
# own port, separately from the chat models, because it is tiny.
EMBED_FILE="$DIR/embed.gguf"
EMBED_URL="$HF/ggml-org/models/resolve/main/bert-bge-small/ggml-model-f16.gguf"
EMBED_SHA=f0b2fef971e8366438bfd2d9aefea1b0115919389448806d290237f638bae999
EMBED_MB=68
EMBED_PORT=8081

# Sets ALIAS MB CTX URL SHA OLD EXTRA FILE for one model
info() {
  CTX=4096
  EXTRA=""
  case "$1" in
    lfm350)
      ALIAS=LFM2.5-350M; MB=219
      URL="$HF/LiquidAI/LFM2.5-350M-GGUF/resolve/main/LFM2.5-350M-QAD-Q4_0.gguf"
      SHA=3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d
      OLD="$HOME/lfm.gguf"
      EXTRA="--temp 0.1 --top-k 50 --repeat-penalty 1.05" ;;
    smollm)
      ALIAS=SmolLM2-360M; MB=386; CTX=2048
      URL="$HF/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf"
      SHA=48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201
      OLD="$HOME/model.gguf" ;;
    qwen)
      ALIAS=Qwen3.5-0.8B; MB=563
      URL="$HF/ggml-org/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_0.gguf"
      SHA=57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf
      OLD="$HOME/qwen.gguf"
      EXTRA="--reasoning off" ;;
    lfm1200)
      ALIAS=LFM2.5-1.2B; MB=696
      URL="$HF/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/main/LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf"
      SHA=bb741ebb106d543e9de114b843a3d3d73d51c74b5801e69da2abde821a0cb3e1
      OLD="$HOME/lfm.gguf"
      EXTRA="--temp 0.1 --top-k 50 --repeat-penalty 1.05" ;;
    coder)
      ALIAS=Qwen2.5-Coder-0.5B; MB=429
      URL="$HF/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_0.gguf"
      SHA=9739055e046d62a937e5b7879012209ef40ebea8a1569a96028de491f3f091d5
      OLD="" ;;
    *) return 1 ;;
  esac
  FILE="$DIR/$1.gguf"
}

# True if the file exists and has the given SHA-256
matches() {
  [ -f "$1" ] && echo "$2  $1" | sha256sum -c - >/dev/null 2>&1
}

# Downloads $2 (checksum $3, size $4 MB) to $1, resuming a partial download
# ($1.part) and verifying the checksum before keeping it.
fetch() {
  out=$1; url=$2; sha=$3; mb=$4
  if matches "$out" "$sha"; then echo "OK (already installed)"; return 0; fi

  part="$out.part"
  if ! matches "$part" "$sha"; then
    have=0
    [ -f "$part" ] && have=$(( $(wc -c < "$part") / 1000000 ))
    free=$(( $(df -Pk "$(dirname "$out")" | awk 'NR==2 {print $4}') / 1000 ))
    if [ "$free" -lt $(( mb - have + 100 )) ]; then
      echo "NOT ENOUGH SPACE: $free MB free, about $(( mb - have + 100 )) MB needed"
      return 1
    fi
    echo "Downloading $mb MB..."
    if ! curl -fL -C - --retry 3 -o "$part" "$url"; then
      echo "DOWNLOAD STOPPED. Run 'get' again to continue."
      return 1
    fi
    if ! matches "$part" "$sha"; then
      rm -f "$part"
      echo "CHECKSUM FAILED. The bad file was deleted."
      return 1
    fi
  fi
  mv "$part" "$out" && echo "OK (checksum matches)"
}

get_one() {
  info "$1"
  echo "== $ALIAS"
  if matches "$FILE" "$SHA"; then echo "OK (already installed)"; return 0; fi

  # Reuse an earlier download. The link keeps your old commands working.
  if [ ! -L "$OLD" ] && matches "$OLD" "$SHA"; then
    mv "$OLD" "$FILE" && ln -s "$FILE" "$OLD" && echo "OK (moved your earlier download)"
    return
  fi

  fetch "$FILE" "$URL" "$SHA" "$MB"
}

get_embed() {
  echo "== Embedding model (for RAG)"
  fetch "$EMBED_FILE" "$EMBED_URL" "$EMBED_SHA" "$EMBED_MB"
}

get() {
  mkdir -p "$DIR" || return 1
  failed=0
  for m in $ALL; do
    get_one "$m" || failed=$((failed + 1))
  done
  get_embed || failed=$((failed + 1))
  echo
  if [ "$failed" -ne 0 ]; then
    echo "$failed model(s) not installed. Run: sh models.sh get"
    return 1
  fi
  echo "All 5 chat models and the embedding model are installed."
}

list() {
  for m in $ALL; do
    info "$m"
    if [ -f "$FILE" ]; then state=installed; else state=missing; fi
    printf '%-8s %-13s %4s MB  %s\n' "$m" "$ALIAS" "$MB" "$state"
  done
  if [ -f "$EMBED_FILE" ]; then state=installed; else state=missing; fi
  printf '%-8s %-13s %4s MB  %s\n' "embed" "bert-bge-small" "$EMBED_MB" "$state"
}

# True if the server and the API key file are ready
ready() {
  [ -x "$SERVER" ] || { echo "llama-server not found: $SERVER"; return 1; }
  [ -s "$KEY" ] || { echo "API key file missing: $KEY"; return 1; }
}

# Stops a running server (and the ragweb page, if it's up) and waits until
# they're gone. rag_web.py is a Python script, not a compiled binary, so it
# doesn't keep its own name as its process name the way llama-server does -
# pkill has to match it by its full command line ("-f") instead.
stop_server() {
  pkill llama-server
  pkill -f "$RAGWEBPY"
  n=0
  while { pgrep llama-server >/dev/null || pgrep -f "$RAGWEBPY" >/dev/null; } && [ "$n" -lt 20 ]; do
    n=$((n + 1))
    if [ "$n" -eq 10 ]; then pkill -9 llama-server; pkill -9 -f "$RAGWEBPY"; fi
    sleep 1
  done
}

wake_lock() {
  command -v termux-wake-lock >/dev/null && termux-wake-lock
}

# Starts the embedding model in the background, on its own port, if it has
# been downloaded. Needed only for rag-index/ask; harmless otherwise. It
# exits with the rest when you press Ctrl+C: "pkill llama-server" (in
# stop_server, above) matches it too, same as the chat server.
maybe_start_embed() {
  if matches "$EMBED_FILE" "$EMBED_SHA"; then
    "$SERVER" -m "$EMBED_FILE" --embedding --host 127.0.0.1 --port "$EMBED_PORT" \
      --api-key-file "$KEY" >"$DIR/embed.log" 2>&1 &
    echo "Embedding model running on port $EMBED_PORT (for RAG)."
  else
    echo "Embedding model not installed - rag-index/ask won't work. Run: sh models.sh get"
  fi
}

# True if the embedding server is up and answering (it has no API key check,
# so a plain request is enough)
embed_up() {
  curl -fsS -m 2 "http://127.0.0.1:$EMBED_PORT/health" >/dev/null 2>&1
}

# Starts the embedding model if nothing is answering on its port yet, and
# waits until it is ready. Used by rag-index/ask when run on their own
# (run/web already start it for you; this covers using rag-index/ask
# without either of those active). Once started this way it is left
# running in the background so later calls are instant - stop it together
# with everything else by running "sh models.sh run NAME" or "web" (which
# restart it cleanly) or by hand with "pkill llama-server".
ensure_embed() {
  embed_up && return 0
  matches "$EMBED_FILE" "$EMBED_SHA" || { echo "Embedding model not installed. Run: sh models.sh get"; return 1; }
  mkdir -p "$DIR" || return 1
  wake_lock
  "$SERVER" -m "$EMBED_FILE" --embedding --host 127.0.0.1 --port "$EMBED_PORT" \
    --api-key-file "$KEY" >"$DIR/embed.log" 2>&1 &
  echo "Starting the embedding model (first time only; it keeps running after)..."
  n=0
  while ! embed_up && [ "$n" -lt 60 ]; do
    n=$((n + 1))
    sleep 1
  done
  embed_up || { echo "Embedding model did not come up - check $DIR/embed.log"; return 1; }
}

run() {
  info "$1" || { echo "Choose a model: $ALL"; return 1; }
  [ -f "$FILE" ] || { echo "$ALIAS is not installed. Run: sh models.sh get"; return 1; }
  ready || return 1

  # Only one model at a time: stop the running server first
  stop_server
  wake_lock
  maybe_start_embed
  echo "Starting $ALIAS. Stop it with Ctrl+C."
  # Ctrl+C only reaches this process; the embedding model above runs in the
  # background in its own process group, so stop_server (which finds it by
  # name) is what actually stops it too.
  trap 'stop_server; exit 0' INT TERM
  # EXTRA holds several options, so it is deliberately not quoted
  "$SERVER" -m "$FILE" -c "$CTX" -t "${THREADS:-4}" \
    --host 0.0.0.0 --port 8080 --api-key-file "$KEY" \
    --cors-origins localhost --cache-ram "$CACHE" --alias "$ALIAS" $EXTRA
  stop_server
}

# Turns "--temp 0.1 --top-k 50" into the lines "temp = 0.1" and "top-k = 50"
preset_lines() {
  while [ "$#" -ge 2 ]; do
    echo "${1#--} = $2"
    shift 2
  done
}

# Writes the model list that fills the menu in the web page
write_preset() {
  count=0
  {
    echo "version = 1"
    for m in $ALL; do
      info "$m"
      [ -f "$FILE" ] || continue
      count=$((count + 1))
      printf '\n[%s]\nmodel = %s\nc = %s\n' "$ALIAS" "$FILE" "$CTX"
      preset_lines $EXTRA
    done
  } > "$PRESET"
}

web() {
  ready || return 1
  mkdir -p "$DIR" || return 1
  write_preset || return 1
  if [ "$count" -eq 0 ]; then
    echo "No models installed. Run: sh models.sh get"
    return 1
  fi

  stop_server
  wake_lock
  maybe_start_embed
  echo "Starting the menu with $count model(s). Stop it with Ctrl+C."
  trap 'stop_server; exit 0' INT TERM
  # --models-max 1: only one model stays in memory
  "$SERVER" --models-preset "$PRESET" --models-max 1 -t "${THREADS:-4}" \
    --host 0.0.0.0 --port 8080 --api-key-file "$KEY" \
    --cors-origins localhost --cache-ram "$CACHE"
  stop_server
}

# Same as "web", but also starts rag_web.py: a second, simpler page (on
# RAGWEB_PORT) with a model dropdown AND a "use my notes" toggle. The
# official web page itself can't do this - its model list is real model
# files it loads directly, with no slot for an extra step like retrieval -
# so this is a separate page that does the retrieval itself before asking
# the chat model, reusing rag.py for that part.
ragweb() {
  [ -f "$RAGPY" ] || { echo "rag.py not found: $RAGPY (save it next to models.sh and copy it to the phone too)"; return 1; }
  [ -f "$RAGWEBPY" ] || { echo "rag_web.py not found: $RAGWEBPY (save it next to models.sh and copy it to the phone too)"; return 1; }
  have_python || return 1
  ready || return 1
  mkdir -p "$DIR" || return 1
  write_preset || return 1
  if [ "$count" -eq 0 ]; then
    echo "No models installed. Run: sh models.sh get"
    return 1
  fi
  matches "$EMBED_FILE" "$EMBED_SHA" || { echo "Embedding model not installed. Run: sh models.sh get"; return 1; }

  # Comma-separated aliases of every installed chat model, for the page's dropdown
  models_list=""
  for m in $ALL; do
    info "$m"
    [ -f "$FILE" ] || continue
    models_list="${models_list:+$models_list,}$ALIAS"
  done

  stop_server
  wake_lock
  maybe_start_embed
  RAG_KEY_FILE="$KEY" RAG_EMBED_URL="http://127.0.0.1:$EMBED_PORT" \
    RAG_CHAT_URL="http://127.0.0.1:8080" RAG_STORE="$DIR/rag_index.json" \
    RAG_WEB_MODELS="$models_list" RAG_WEB_PORT="$RAGWEB_PORT" \
    RAG_WEB_HISTORY="$DIR/ragweb_history.json" GOOGLE_KEY_FILE="$GOOGLE_KEY" \
    python3 "$RAGWEBPY" >"$DIR/ragweb.log" 2>&1 &
  echo "RAG chat page: http://<phone-ip>:$RAGWEB_PORT - stop everything with Ctrl+C."
  trap 'stop_server; exit 0' INT TERM
  # --models-max 1: only one model stays in memory (same router as "web")
  "$SERVER" --models-preset "$PRESET" --models-max 1 -t "${THREADS:-4}" \
    --host 0.0.0.0 --port 8080 --api-key-file "$KEY" \
    --cors-origins localhost --cache-ram "$CACHE"
  stop_server
}

# Rebuilds llama-server with the model menu turned on (Android needs the
# extra settings; they follow the Termux llama-cpp package)
setup() {
  [ -f "$SRC/CMakeLists.txt" ] || { echo "llama.cpp not found: $SRC"; return 1; }
  pkg install -y libandroid-spawn || return 1
  stop_server   # the build needs the memory
  wake_lock
  flags="-mfpu=neon-vfpv4 -D_GNU_SOURCE -DSUBPROCESS_SPAWN_VIA_FORK=1"
  HF_UI_VERSION="$UI_VERSION" cmake -S "$SRC" -B "$SRC/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
    -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_USE_PREBUILT_UI=ON -DLLAMA_OPENSSL=OFF -DLLAMA_SUBPROCESS=ON \
    -DCMAKE_C_FLAGS="$flags" -DCMAKE_CXX_FLAGS="$flags" \
    -DCMAKE_EXE_LINKER_FLAGS="-landroid-spawn" || return 1
  if ! cmake --build "$SRC/build" --target llama-server -j2; then
    echo "BUILD FAILED. Copy the first line that says 'error:'."
    return 1
  fi
  echo "Done. Now run: sh models.sh web"
}

# True if python3 is available, with a hint if not
have_python() {
  command -v python3 >/dev/null || { echo "Python not installed. Run: pkg install -y python"; return 1; }
}

rag_index() {
  [ -f "$RAGPY" ] || { echo "rag.py not found: $RAGPY (save it next to models.sh and copy it to the phone too)"; return 1; }
  have_python || return 1
  [ -n "${1:-}" ] || { echo "Usage: sh models.sh rag-index FOLDER"; return 1; }
  ensure_embed || return 1
  RAG_KEY_FILE="$KEY" RAG_EMBED_URL="http://127.0.0.1:$EMBED_PORT" \
    RAG_STORE="$DIR/rag_index.json" python3 "$RAGPY" index "$1"
}

ask() {
  [ -f "$RAGPY" ] || { echo "rag.py not found: $RAGPY (save it next to models.sh and copy it to the phone too)"; return 1; }
  have_python || return 1
  [ -n "${1:-}" ] || { echo "Usage: sh models.sh ask \"question\" [NAME]"; echo "NAME: $ALL (default: lfm1200)"; return 1; }
  info "${2:-lfm1200}" || { echo "Choose a model: $ALL"; return 1; }
  ensure_embed || return 1
  # The chat model itself still needs "sh models.sh run NAME" or "web"
  # going in another session - that part isn't auto-started, since picking
  # which model to load (and unloading whatever's already running) is a
  # bigger decision than starting the small embedding model is.
  RAG_KEY_FILE="$KEY" RAG_EMBED_URL="http://127.0.0.1:$EMBED_PORT" \
    RAG_STORE="$DIR/rag_index.json" python3 "$RAGPY" ask "$1" --model "$ALIAS" --show-sources
}

case "${1:-}" in
  get)  get ;;
  list) list ;;
  run)  run "${2:-}" ;;
  setup) setup ;;
  web)  web ;;
  ragweb) ragweb ;;
  rag-index) rag_index "${2:-}" ;;
  ask)  ask "${2:-}" "${3:-}" ;;
  *)    echo "Use: sh models.sh get | list | run NAME | setup | web | ragweb | rag-index FOLDER | ask \"question\" [NAME]"
        echo "NAME: $ALL"
        exit 1 ;;
esac
