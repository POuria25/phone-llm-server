#!/usr/bin/env python3
"""Small, dependency-free RAG helper for the phone's llama.cpp server.

Two jobs:
  index  -- read your own .txt/.md files, split them into chunks, embed
            each chunk, and save the result to a local JSON file.
  ask    -- embed your question, find the closest saved chunks, and send
            them along with your question to the chat model.

Talks to two llama-server processes over plain HTTP: one started with
--embedding (default port 8081) and the ordinary chat router (default
port 8080). No third-party packages needed -- only the Python standard
library, so it runs as-is in Termux.
"""
import argparse, json, math, os, re, sys, time, urllib.request, urllib.error

EMBED_URL = os.environ.get("RAG_EMBED_URL", "http://127.0.0.1:8081")
CHAT_URL = os.environ.get("RAG_CHAT_URL", "http://127.0.0.1:8080")
KEY_FILE = os.environ.get("RAG_KEY_FILE", os.path.expanduser("~/key.txt"))
STORE = os.environ.get("RAG_STORE", os.path.expanduser("~/models/rag_index.json"))
# Chunks are split by character count, not real tokenization (no tokenizer
# library here -- stdlib only). Plain English runs roughly 1 token per 4
# characters, but dense text (hex dumps, disassembly, tables) can run far
# denser -- closer to 1 token per character in the worst case. Keeping this
# well under the embedding model's 512-token ceiling, even at that worst
# case, is what keeps a chunk from ever being too large for it to accept.
MAX_CHARS = 400


class TooLarge(Exception):
    """The embedding server rejected an input as too big for its batch size.
    Recoverable: split the group and retry the smaller pieces."""


def read_key():
    try:
        with open(KEY_FILE) as f:
            return f.read().strip()
    except OSError:
        return ""


def post(base, path, body, key):
    data = json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={
        "Content-Type": "application/json",
        **({"Authorization": "Bearer " + key} if key else {}),
    })
    # A llama-server that answered /health a moment ago (models.sh's
    # ensure_embed/maybe_start_embed check that before handing off to us)
    # can still answer an actual request with "Loading model" for a few
    # seconds after -- /health and a model finishing its load aren't
    # perfectly in lockstep on this hardware. Treat that one case as
    # transient and wait it out, same pacing as ensure_embed's own
    # startup wait, instead of aborting an indexing run over it.
    deadline = time.monotonic() + 60
    warned = False
    while True:
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code == 500 and "too large to process" in msg:
                raise TooLarge(msg)
            if e.code == 503 and "Loading model" in msg and time.monotonic() < deadline:
                if not warned:
                    print("  (embedding model still loading, waiting...)")
                    warned = True
                time.sleep(1)
                continue
            raise SystemExit(f"{base}{path} -> HTTP {e.code}: {msg}")
        except urllib.error.URLError as e:
            raise SystemExit(f"Can't reach {base}{path}: {e.reason}. Is that server running?")


def embed(texts, key):
    """Returns one normalized vector per input string, in order. Can raise
    TooLarge (see embed_group, which handles it) as well as SystemExit."""
    out = post(EMBED_URL, "/v1/embeddings", {"input": texts}, key)
    by_index = sorted(out["data"], key=lambda d: d["index"])
    return [d["embedding"] for d in by_index]


def embed_group(texts, key):
    """Like embed(), but copes with a chunk that's denser than its character
    count suggested: if the server rejects the whole group as too large, it
    retries smaller halves instead of giving up, and if a single text is
    still too large for the model on its own, that one entry comes back as
    None (skipped) instead of failing the rest of the run."""
    if not texts:
        return []
    try:
        return embed(texts, key)
    except TooLarge:
        if len(texts) == 1:
            return [None]
        mid = len(texts) // 2
        return embed_group(texts[:mid], key) + embed_group(texts[mid:], key)


def chunk_text(text, max_chars=MAX_CHARS):
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        # A single oversized paragraph is hard-split on its own.
        while len(p) > max_chars:
            if cur:
                chunks.append(cur); cur = ""
            chunks.append(p[:max_chars]); p = p[max_chars:]
        if not p:
            continue
        if cur and len(cur) + 2 + len(p) > max_chars:
            chunks.append(cur); cur = p
        else:
            cur = (cur + "\n\n" + p) if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def collect_files(folder):
    found = []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith((".txt", ".md")):
                found.append(os.path.join(root, name))
    return sorted(found)


def load_store():
    """Returns the saved index, or None if there isn't one (yet, or it's unreadable)."""
    try:
        with open(STORE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def save_store(folder, chunks):
    # Write to a temp file and rename over the real one, so a crash or a
    # killed process mid-write can't leave a half-written, unreadable index.
    os.makedirs(os.path.dirname(STORE), exist_ok=True)
    tmp = STORE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"folder": os.path.abspath(folder), "chunks": chunks}, f)
    os.replace(tmp, STORE)


def cmd_index(args):
    key = read_key()
    files = collect_files(args.folder)
    if not files:
        raise SystemExit(f"No .txt or .md files found under {args.folder}")
    records = []  # {source, text}, every chunk this folder should produce
    for path in files:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError as e:
            print(f"skip {path}: {e}"); continue
        for c in chunk_text(text):
            records.append({"source": os.path.relpath(path, args.folder), "text": c})
    if not records:
        raise SystemExit("Found files, but no non-empty text in them.")

    # Reuse vectors already saved for this same folder. This is what makes
    # indexing a big folder safe to interrupt: re-running "index" afterwards
    # only embeds whatever wasn't finished (or is new/changed) last time,
    # instead of starting over from scratch.
    existing = load_store()
    done = {}
    if existing and existing.get("folder") == os.path.abspath(args.folder):
        done = {(r["source"], r["text"]): r["vector"] for r in existing["chunks"]}

    out = []   # chunks we already have a vector for -- what gets saved
    todo = []  # records still needing an embedding call
    for r in records:
        v = done.get((r["source"], r["text"]))
        if v is not None:
            out.append({"source": r["source"], "text": r["text"], "vector": v})
        else:
            todo.append(r)

    if out:
        print(f"{len(out)} chunk(s) already embedded, reusing.")
    if not todo:
        save_store(args.folder, out)
        print(f"Nothing new. {len(out)} chunk(s) total in {STORE}")
        return

    print(f"{len(files)} file(s), {len(records)} chunk(s), {len(todo)} to embed...")
    batch = 16
    skipped = 0
    try:
        for i in range(0, len(todo), batch):
            group = todo[i:i + batch]
            vecs = embed_group([r["text"] for r in group], key)
            for r, v in zip(group, vecs):
                if v is None:
                    skipped += 1
                    print(f"  skip (too dense for the embedding model, even alone): "
                          f"{r['source']}: {r['text'][:60]!r}")
                    continue
                out.append({"source": r["source"], "text": r["text"], "vector": v})
            save_store(args.folder, out)  # saved after every batch, not just at the end
            print(f"  {min(i + batch, len(todo))}/{len(todo)}")
    except SystemExit:
        print(f"Stopped early - {len(out)} chunk(s) saved so far. "
              "Run index again on the same folder to pick up where this left off.")
        raise
    note = f" ({skipped} chunk(s) skipped - too dense to embed)" if skipped else ""
    print(f"Saved {len(out)} chunks to {STORE}{note}")


def retrieve(question, top, key):
    """Returns the `top` saved chunks closest to `question` (each a dict
    with "source" and "text"). Raises SystemExit with a clear message if
    there's no index yet, or if the question itself can't be embedded --
    shared by the CLI "ask" command and rag_web.py's browser page."""
    store = load_store()
    if not store or not store.get("chunks"):
        raise SystemExit(f"No index yet at {STORE}. Run: index <folder> first.")
    chunks = store["chunks"]
    q_vec = embed_group([question], key)[0]
    if q_vec is None:
        raise SystemExit("Your question is too long/dense for the embedding model - try asking something shorter.")
    # Vectors are already normalized by the embedding server (--embd-normalize,
    # default 2 = Euclidean), so plain dot product is cosine similarity.
    scored = sorted(chunks, key=lambda r: -sum(a * b for a, b in zip(q_vec, r["vector"])))
    return scored[:top]


def build_prompt(question, matches):
    """The prompt sent to the chat model: the question plus its matches."""
    context = "\n\n---\n\n".join(f"From {r['source']}:\n{r['text']}" for r in matches)
    return (
        "Use the following notes to answer the question. "
        "If the notes don't contain the answer, say so instead of guessing.\n\n"
        f"{context}\n\n---\n\nQuestion: {question}"
    )


def cmd_ask(args):
    key = read_key()
    top = retrieve(args.question, args.top, key)
    if args.show_sources:
        for r in top:
            print(f"  [match] {r['source']}: {r['text'][:80]!r}")
    body = {"model": args.model, "max_tokens": args.max_tokens,
            "messages": [{"role": "user", "content": build_prompt(args.question, top)}]}
    out = post(CHAT_URL, "/v1/chat/completions", body, key)
    print(out["choices"][0]["message"]["content"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="embed every .txt/.md file in a folder")
    p.add_argument("folder")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="ask a question using the saved index")
    p.add_argument("question")
    p.add_argument("--model", required=True, help="the chat model's alias, e.g. LFM2.5-1.2B")
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--show-sources", action="store_true")
    p.set_defaults(func=cmd_ask)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
