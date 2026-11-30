#!/usr/bin/env python3
"""A small browser chat page with a "use my notes" (RAG) option, next to
the phone's llama.cpp chat server.

llama.cpp's own web UI only lists real model files it can load directly --
there's no slot in it for an extra step like retrieval, so this is a
separate page on its own port, reusing rag.py for the embedding/retrieval
logic and talking to the same chat server (RAG_CHAT_URL) everything else
in this project uses. No third-party packages -- stdlib only, plus rag.py
in the same folder.

Configured the same way as rag.py, via environment variables:
  RAG_KEY_FILE, RAG_EMBED_URL, RAG_CHAT_URL, RAG_STORE  (same meaning as in rag.py)
  RAG_WEB_PORT      port to serve this page on (default 8082)
  RAG_WEB_MODELS    comma-separated model aliases for the dropdown
  RAG_WEB_HISTORY   where conversations are saved (default ~/models/ragweb_history.json)
  GOOGLE_KEY_FILE   API key + search-engine id for the "also check Google?"
                    follow-up offer (default ~/google_search.txt, see the README)

Conversation history lives in that one JSON file on the phone (same
atomic-save pattern as rag.py's index), not in browser storage -- so it's
the same history from any device on your network, and it survives a
browser cache clear or a switch from phone to laptop.
"""
import http.server, json, os, sys, threading, time, urllib.error, urllib.parse, urllib.request, uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rag  # same folder as this file

PORT = int(os.environ.get("RAG_WEB_PORT", "8082"))
MODELS = [m for m in os.environ.get("RAG_WEB_MODELS", "").split(",") if m]
HISTORY_FILE = os.environ.get("RAG_WEB_HISTORY", os.path.expanduser("~/models/ragweb_history.json"))
GOOGLE_KEY_FILE = os.environ.get("GOOGLE_KEY_FILE", os.path.expanduser("~/google_search.txt"))
# A whole attached file goes straight into the prompt (no chunking/retrieval
# like notes get), so it's capped hard here -- the on-device chat models have
# a small context window, and a multi-thousand-line file would either blow
# past it or crowd out the question itself. Same char-not-token reasoning as
# rag.py's MAX_CHARS: no tokenizer here, so this stays conservative.
MAX_ATTACH_CHARS = 8000
# Guards every read-modify-write of HISTORY_FILE. rag_web.py serves each
# request on its own thread (ThreadingHTTPServer), so two chats finishing
# at the same moment could otherwise race and clobber each other's save.
_history_lock = threading.Lock()


def load_history():
    try:
        with open(HISTORY_FILE, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("conversations"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"conversations": []}


def save_history(data):
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    tmp = HISTORY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, HISTORY_FILE)


def find_conversation(data, cid):
    for c in data["conversations"]:
        if c["id"] == cid:
            return c
    return None


def make_title(question):
    """A short label for the sidebar, set once from the first question in
    a conversation and left alone after that (same as Claude/ChatGPT)."""
    one_line = " ".join(question.split())
    return one_line if len(one_line) <= 48 else one_line[:47].rstrip() + "…"


def read_google_key():
    """Returns (api_key, cx) from GOOGLE_KEY_FILE -- two non-empty lines,
    the API key then the search-engine (cx) id -- or (None, None) if the
    file is missing or incomplete. Both come from a free Google Custom
    Search JSON API setup the person makes themselves (see the README);
    this isn't bundled with the project, and nothing is sent to Google
    unless they've both created that key AND clicked "Search Google" on
    the follow-up offer under a particular reply."""
    try:
        with open(GOOGLE_KEY_FILE, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if len(lines) >= 2:
            return lines[0], lines[1]
    except OSError:
        pass
    return None, None


def google_search(query, api_key, cx, num=4):
    """A handful of web results for `query`: list of {title, link, snippet}.
    Raises SystemExit with a clear message on failure (bad key, quota,
    no network) -- same error style as rag.post(), and caught the same way
    by do_POST below."""
    url = "https://www.googleapis.com/customsearch/v1?" + urllib.parse.urlencode(
        {"key": api_key, "cx": cx, "q": query, "num": num})
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Google search failed: HTTP {e.code}: {e.read().decode()[:300]}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Can't reach Google search: {e.reason}")
    return [{"title": it.get("title", ""), "link": it.get("link", ""), "snippet": it.get("snippet", "")}
            for it in data.get("items", [])]


def build_combined_prompt(question, note_matches, web_results, attachment):
    """The prompt actually sent to the chat model: the question plus
    whichever of notes / web results / an attached file are in play this
    turn. Any mix of the three (or none) is fine -- each becomes its own
    labeled section so the model can tell where each came from."""
    parts = []
    if note_matches:
        ctx = "\n\n---\n\n".join(f"From {r['source']}:\n{r['text']}" for r in note_matches)
        parts.append("Your notes:\n" + ctx)
    if web_results:
        ctx = "\n\n".join(f"[{i + 1}] {r['title']} ({r['link']})\n{r['snippet']}"
                           for i, r in enumerate(web_results))
        parts.append("Web search results:\n" + ctx)
    if attachment:
        parts.append(f"Attached file ({attachment['name']}):\n{attachment['content']}")
    if not parts:
        return question
    context = "\n\n===\n\n".join(parts)
    return ("Use the following to help answer the question. If none of it is relevant, "
            "say so instead of guessing, or just answer from what you already know.\n\n"
            f"{context}\n\n===\n\nQuestion: {question}")

# Raw string (r"""): the markdown-lite renderer below uses JS regexes with
# backslash escapes (\n, \s, \*, ...) -- a normal Python string would try
# to interpret some of those itself (\n becomes an actual newline, \b a
# backspace) and quietly corrupt the JS. Raw keeps every backslash literal.
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phone LLM</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0e13;
    --bg-raised: #151a22;
    --bg-user: #1e2630;
    --line: #232a35;
    --text: #e8e6e0;
    --text-dim: #8b93a1;
    --accent: #e8a33d;
    --accent-weak: rgba(232, 163, 61, .16);
    --danger: #d9684f;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --font-mono: ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 16px/1.5 var(--font-sans);
    -webkit-font-smoothing: antialiased;
  }
  .app { display: flex; min-height: 100dvh; }
  .main { flex: 1; min-width: 0; display: flex; flex-direction: column; min-height: 100dvh; }

  /* --- sidebar: new-chat + past conversations, persisted on the phone --- */
  .sidebar {
    width: 260px; flex-shrink: 0; background: var(--bg-raised);
    border-right: 1px solid var(--line); padding: 10px;
    display: flex; flex-direction: column; gap: 10px;
    height: 100dvh; position: sticky; top: 0;
  }
  .new-chat {
    display: flex; align-items: center; gap: 8px; width: 100%; padding: 9px 12px;
    background: transparent; border: 1px solid var(--line); border-radius: 10px;
    color: var(--text); font: 14px var(--font-sans); cursor: pointer;
  }
  .new-chat:hover { border-color: var(--accent); }
  .new-chat:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .history { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
  .history:empty::before {
    content: "No conversations yet."; color: var(--text-dim); font-size: 13px; padding: 8px 6px;
  }
  .history-item { display: flex; align-items: center; gap: 2px; border-radius: 8px; }
  .history-item button.title {
    flex: 1; min-width: 0; text-align: left; background: none; border: none;
    color: var(--text-dim); font: 13.5px var(--font-sans); padding: 8px; border-radius: 8px;
    cursor: pointer; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .history-item:hover button.title { background: var(--bg-user); color: var(--text); }
  .history-item.active button.title { background: var(--accent-weak); color: var(--text); }
  .history-item button.title:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
  .history-item button.del {
    flex-shrink: 0; background: none; border: none; color: var(--text-dim); cursor: pointer;
    padding: 6px; border-radius: 6px; opacity: .55; display: flex;
  }
  .history-item button.del:hover { opacity: 1; color: var(--danger); background: var(--bg-user); }
  .history-item button.del:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; opacity: 1; }

  .scrim { display: none; }
  .icon-btn {
    display: none; background: none; border: none; color: var(--text); padding: 6px;
    border-radius: 8px; cursor: pointer;
  }
  .icon-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  @media (max-width: 760px) {
    .icon-btn { display: inline-flex; }
    .sidebar {
      position: fixed; top: 0; left: 0; z-index: 20; width: 85vw; max-width: 300px;
      box-shadow: 2px 0 20px rgba(0, 0, 0, .45);
      transform: translateX(-100%); transition: transform .2s ease;
    }
    .app.sidebar-open .sidebar { transform: translateX(0); }
    .app.sidebar-open .scrim {
      display: block; position: fixed; inset: 0; background: rgba(0, 0, 0, .5); z-index: 15;
    }
  }

  /* --- header: app name + the two real controls, nothing else --- */
  header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 10px; padding: 10px 14px; border-bottom: 1px solid var(--line);
    flex-wrap: wrap;
  }
  .header-left { display: flex; align-items: center; gap: 6px; min-width: 0; }
  .brand { font: 13px var(--font-mono); color: var(--text-dim); letter-spacing: .02em; }
  .controls { display: flex; align-items: center; gap: 10px; }
  .sr-only {
    position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0,0,0,0); white-space: nowrap; border: 0;
  }
  .select-wrap { position: relative; display: inline-flex; align-items: center; }
  .select-wrap::after {
    content: ""; position: absolute; right: 11px; pointer-events: none;
    width: 0; height: 0; border-left: 4px solid transparent;
    border-right: 4px solid transparent; border-top: 5px solid var(--text-dim);
  }
  select#model {
    appearance: none; -webkit-appearance: none;
    background: var(--bg-raised); color: var(--text); border: 1px solid var(--line);
    border-radius: 999px; padding: 7px 28px 7px 13px; font: 13px var(--font-sans);
    max-width: 44vw;
  }
  select#model:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  .switch { display: inline-flex; align-items: center; gap: 7px; cursor: pointer; user-select: none; }
  .switch input {
    position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0,0,0,0); border: 0;
  }
  .switch .track {
    width: 32px; height: 19px; border-radius: 999px; background: var(--bg-raised);
    border: 1px solid var(--line); position: relative; transition: background .15s, border-color .15s;
    flex-shrink: 0;
  }
  .switch .thumb {
    position: absolute; top: 2px; left: 2px; width: 13px; height: 13px; border-radius: 50%;
    background: var(--text-dim); transition: transform .15s, background .15s;
  }
  .switch input:checked + .track { background: var(--accent-weak); border-color: var(--accent); }
  .switch input:checked + .track .thumb { transform: translateX(14px); background: var(--accent); }
  .switch input:focus-visible + .track { outline: 2px solid var(--accent); outline-offset: 2px; }
  .switch-label { font-size: 13px; color: var(--text-dim); }
  .switch input:checked ~ .switch-label { color: var(--text); }

  /* --- staged "what's happening right now" indicator, instead of one static spinner --- */
  .processing { display: flex; align-items: center; gap: 10px; padding: 6px 0; }
  .processing-label { font-size: 13.5px; color: var(--text-dim); }

  /* --- "want me to also check Google?" offer, under a reply --- */
  .web-offer { margin-top: 10px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .web-offer-text { font-size: 13.5px; color: var(--text-dim); }
  .web-offer-btn {
    padding: 6px 13px; border-radius: 999px; border: 1px solid var(--line);
    background: transparent; color: var(--text); font: 13px var(--font-sans); cursor: pointer;
  }
  .web-offer-btn.primary { background: var(--accent); color: #1a1407; border-color: var(--accent); }
  .web-offer-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  #status {
    display: none; padding: 8px 14px; font-size: 13px; color: var(--danger);
    border-bottom: 1px solid var(--line);
  }

  /* --- the conversation --- */
  #log {
    flex: 1; overflow-y: auto; padding: 18px 14px 8px;
    display: flex; flex-direction: column; gap: 18px;
  }
  #log::-webkit-scrollbar { width: 6px; }
  #log::-webkit-scrollbar-thumb { background: var(--line); border-radius: 3px; }
  #log:empty::before {
    content: "Ask about your notes, or turn off 'Notes' to chat directly.";
    display: block; margin: 18dvh auto 0; max-width: 30ch; text-align: center;
    color: var(--text-dim); font-size: 14px;
  }
  .shell { width: 100%; max-width: 720px; margin: 0 auto; }
  .turn { display: flex; animation: rise .18s ease-out; }
  .turn.user { justify-content: flex-end; }
  .turn.assistant { justify-content: flex-start; }
  @keyframes rise { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: none; } }

  .bubble {
    background: var(--bg-user); border-radius: 16px; padding: 9px 14px;
    max-width: 82%; white-space: pre-wrap; word-wrap: break-word;
  }
  .content {
    max-width: 68ch; width: 100%; line-height: 1.6; font-size: 15.5px;
  }
  .content.err { color: var(--danger); border-left: 2px solid var(--danger); padding-left: 10px; }
  .content p { margin: 0 0 .7em; }
  .content p:last-child { margin-bottom: 0; }
  .content ul, .content ol { margin: 0 0 .7em; padding-left: 1.3em; }
  .content li { margin: .2em 0; }
  .content code {
    font: 13px var(--font-mono); background: var(--bg-raised);
    padding: .1em .35em; border-radius: 5px;
  }
  .content pre {
    background: var(--bg-raised); border: 1px solid var(--line); border-radius: 10px;
    padding: 10px 12px; overflow-x: auto; margin: 0 0 .7em;
  }
  .content pre code { background: none; padding: 0; }
  .content strong { font-weight: 650; }

  .dots { display: inline-flex; gap: 4px; padding: 6px 0; }
  .dots span {
    width: 6px; height: 6px; border-radius: 50%; background: var(--text-dim);
    animation: pulse 1.1s ease-in-out infinite;
  }
  .dots span:nth-child(2) { animation-delay: .15s; }
  .dots span:nth-child(3) { animation-delay: .3s; }
  @keyframes pulse { 0%, 80%, 100% { opacity: .25; transform: scale(.8); } 40% { opacity: 1; transform: scale(1); } }

  .meta {
    margin-top: 8px; font-size: 12px; color: var(--text-dim); font-family: var(--font-mono); opacity: .8;
  }
  .sources {
    margin-top: 6px; font-size: 12.5px; color: var(--text-dim); font-family: var(--font-mono);
  }
  .sources summary { cursor: pointer; }
  .sources summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .source-item { margin-top: 6px; padding: 6px 0 0 10px; border-left: 1px solid var(--line); }
  .source-name { color: var(--text); }
  .source-name a { color: inherit; text-decoration: none; }
  .source-name a:hover { text-decoration: underline; }
  .source-snip { margin-top: 2px; opacity: .8; }
  .attach-tag { margin-top: 6px; font-size: 12px; opacity: .75; }

  /* --- composer --- */
  .composer-wrap {
    position: sticky; bottom: 0; background: var(--bg);
    padding: 8px 14px calc(10px + env(safe-area-inset-bottom));
  }
  .chip-row { display: flex; gap: 6px; padding: 0 4px 6px; flex-wrap: wrap; }
  .chip {
    display: inline-flex; align-items: center; gap: 6px; max-width: 100%;
    background: var(--bg-raised); border: 1px solid var(--line); border-radius: 999px;
    padding: 5px 7px 5px 12px; font-size: 12.5px; color: var(--text-dim);
  }
  .chip .name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 220px; }
  .chip button {
    flex-shrink: 0; background: none; border: none; color: var(--text-dim); cursor: pointer;
    padding: 2px 4px; border-radius: 50%; font-size: 14px; line-height: 1;
  }
  .chip button:hover { color: var(--danger); }
  form#f {
    display: flex; align-items: flex-end; gap: 2px; background: var(--bg-raised);
    border: 1px solid var(--line); border-radius: 24px; padding: 6px 6px 6px 8px;
  }
  .attach-btn {
    flex-shrink: 0; width: 34px; height: 34px; border-radius: 50%; border: none;
    background: transparent; color: var(--text-dim); display: flex; align-items: center;
    justify-content: center; cursor: pointer;
  }
  .attach-btn:hover { background: var(--bg-user); color: var(--text); }
  .attach-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  textarea#q {
    flex: 1; background: transparent; color: var(--text); border: none; resize: none;
    font: 15.5px/1.5 var(--font-sans); padding: 7px 0; max-height: 160px; overflow-y: auto;
  }
  textarea#q:focus { outline: none; }
  textarea#q::placeholder { color: var(--text-dim); }
  button#send {
    flex-shrink: 0; width: 38px; height: 38px; border-radius: 50%; border: none;
    background: var(--accent); color: #1a1407; display: flex; align-items: center;
    justify-content: center; cursor: pointer; transition: transform .1s, background .15s;
  }
  button#send:disabled { background: var(--line); color: var(--text-dim); cursor: default; }
  button#send:not(:disabled):active { transform: scale(.92); }
  button#send:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: .001ms !important; animation-iteration-count: 1 !important;
      transition-duration: .001ms !important;
    }
  }
</style>
</head>
<body>
<div class="app" id="app">
  <aside class="sidebar" id="sidebar">
    <button class="new-chat" id="newchat" type="button">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
           stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M12 5v14M5 12h14"/>
      </svg>
      New chat
    </button>
    <div class="history" id="history" aria-label="Conversation history"></div>
  </aside>
  <div class="scrim" id="scrim"></div>
  <div class="main">
    <header>
      <div class="header-left">
        <button class="icon-btn" id="menu" type="button" aria-label="Toggle history"
                aria-expanded="false" aria-controls="sidebar">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor"
               stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M4 7h16M4 12h16M4 17h16"/>
          </svg>
        </button>
        <span class="brand">phone-llm</span>
      </div>
      <div class="controls">
        <label class="sr-only" for="model">Model</label>
        <div class="select-wrap"><select id="model"></select></div>
        <label class="switch" title="Answer using your indexed notes">
          <input type="checkbox" id="userag" checked>
          <span class="track"><span class="thumb"></span></span>
          <span class="switch-label">Notes</span>
        </label>
      </div>
    </header>
    <div id="status"></div>
    <div id="log" class="shell" aria-live="polite" aria-relevant="additions"></div>
    <div class="composer-wrap">
      <div class="chip-row shell" id="chipRow"></div>
      <form id="f" class="shell">
        <label class="attach-btn" for="fileInput" title="Attach a text file" aria-label="Attach a file">
          <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor"
               stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21.44 11.05 12.25 20.24a5 5 0 0 1-7.07-7.07l8.49-8.49a3.5 3.5 0 0 1 4.95 4.95l-8.49 8.49a1.5 1.5 0 0 1-2.12-2.12l7.78-7.78"/>
          </svg>
        </label>
        <input type="file" id="fileInput" class="sr-only"
               accept=".txt,.md,.csv,.json,.log,.py,.js,.ts,.html,.css,.yaml,.yml">
        <textarea id="q" rows="1" placeholder="Ask something..." required></textarea>
        <button id="send" type="submit" aria-label="Send">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor"
               stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 19V5M5 12l7-7 7 7"/>
          </svg>
        </button>
      </form>
    </div>
  </div>
</div>
<script>
const MODELS = __MODELS__;
const sel = document.getElementById('model');
for (const m of MODELS) {
  const o = document.createElement('option'); o.value = m; o.textContent = m; sel.appendChild(o);
}
if (MODELS.length === 0) {
  const s = document.getElementById('status');
  s.textContent = 'No models installed. Run: sh models.sh get';
  s.style.display = 'block';
}

const log = document.getElementById('log');
const form = document.getElementById('f');
const qbox = document.getElementById('q');
const sendBtn = document.getElementById('send');

function autoresize() {
  qbox.style.height = 'auto';
  qbox.style.height = Math.min(qbox.scrollHeight, 160) + 'px';
}
qbox.addEventListener('input', autoresize);
qbox.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    form.requestSubmit();
  }
});

// --- attach a file for just this one question (not saved to Notes/RAG) ---
const fileInput = document.getElementById('fileInput');
const chipRow = document.getElementById('chipRow');
const MAX_ATTACH_BYTES = 2 * 1024 * 1024; // the server trims further before it reaches the model
let attachedFile = null; // { name, content }

function renderChip() {
  chipRow.innerHTML = '';
  if (!attachedFile) return;
  const chip = document.createElement('span'); chip.className = 'chip';
  const name = document.createElement('span'); name.className = 'name'; name.textContent = attachedFile.name;
  const rm = document.createElement('button'); rm.type = 'button';
  rm.setAttribute('aria-label', 'Remove attachment'); rm.textContent = '×';
  rm.addEventListener('click', () => { attachedFile = null; fileInput.value = ''; renderChip(); });
  chip.appendChild(name); chip.appendChild(rm);
  chipRow.appendChild(chip);
}

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  if (!file) return;
  if (file.size > MAX_ATTACH_BYTES) {
    const s = document.getElementById('status');
    s.textContent = "That file's too big to attach (2MB max).";
    s.style.display = 'block';
    fileInput.value = '';
    return;
  }
  const reader = new FileReader();
  reader.onload = () => { attachedFile = { name: file.name, content: reader.result }; renderChip(); };
  reader.onerror = () => { attachedFile = null; renderChip(); };
  reader.readAsText(file);
});

// Every question searches notes automatically (if the Notes toggle is on);
// Google is never searched up front -- it's offered as a follow-up question
// under the reply instead (appendWebOffer, below), and only when a key is
// actually on file.
let googleConfigured = false;
fetch('/api/google_status').then(r => r.json()).then((d) => { googleConfigured = !!d.configured; }).catch(() => {});

// Staged "what's happening" indicator: the dots never change, but the label
// above them does, so a question that searches notes first and thinks
// second actually reads that way instead of one unchanging spinner.
function startProcessing(el, labels) {
  let i = 0;
  const render = () => {
    el.innerHTML = '<div class="processing" role="status"><div class="dots"><span></span><span></span>' +
                   '<span></span></div><span class="processing-label">' + escapeHtml(labels[i]) + '</span>' +
                   '<span class="sr-only">Thinking</span></div>';
  };
  render();
  let timer = null;
  if (labels.length > 1) {
    timer = setInterval(() => {
      if (i < labels.length - 1) { i++; render(); } else { clearInterval(timer); }
    }, 650);
  }
  return () => { if (timer) clearInterval(timer); };
}

// The "want me to also check Google?" offer under a notes/LLM reply.
// Clicking it both answers the permission question and triggers the search
// in one step -- nothing is sent off the phone until this button is pressed.
function appendWebOffer(container, question, useRagThen) {
  if (!googleConfigured) return;
  const offer = document.createElement('div');
  offer.className = 'web-offer';
  const text = document.createElement('span');
  text.className = 'web-offer-text'; text.textContent = 'Also check Google for this?';
  const yes = document.createElement('button');
  yes.type = 'button'; yes.className = 'web-offer-btn primary'; yes.textContent = 'Search Google';
  const no = document.createElement('button');
  no.type = 'button'; no.className = 'web-offer-btn'; no.textContent = 'No thanks';
  no.addEventListener('click', () => offer.remove());
  yes.addEventListener('click', async () => {
    const stop = startProcessing(offer, ['Searching Google…', 'Thinking…']);
    offer.className = '';
    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: question, model: sel.value, use_rag: useRagThen,
          conversation_id: currentId, web_search: true, append_only: true,
        }),
      });
      const data = await res.json();
      stop();
      if (!res.ok) {
        offer.className = 'content err';
        offer.textContent = data.error || ('HTTP ' + res.status);
        return;
      }
      // The follow-up becomes its own assistant turn -- same shape as a
      // reloaded conversation renders it, not a block nested inside the
      // first reply.
      offer.remove();
      const webEl = addTurn('assistant');
      webEl.innerHTML = renderMarkdown(data.reply);
      appendMeta(webEl, data.tokens, data.elapsed);
      appendSources(webEl, data.sources);
      webEl.closest('.turn').scrollIntoView({ behavior: 'smooth', block: 'end' });
      currentId = data.conversation_id;
      refreshHistory();
    } catch (err) {
      stop();
      offer.className = 'content err';
      offer.textContent = 'Request failed: ' + err;
    }
  });
  offer.appendChild(text); offer.appendChild(yes); offer.appendChild(no);
  container.appendChild(offer);
}

// Small, dependency-free markdown: just enough for what a chat model
// actually writes (paragraphs, lists, *bold*, `code`, fenced code blocks).
// Escapes HTML first since this is model output, not trusted markup.
function escapeHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}
function renderMarkdown(raw) {
  const blocks = [];
  // ```lang\ncode``` -- the optional language tag on the opening fence
  // (python, js, bash, ...) is consumed and dropped, not left as a stray
  // first line of the code block.
  let text = escapeHtml(raw).replace(/```[ \t]*([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, _lang, code) => {
    blocks.push('<pre><code>' + code.replace(/\n$/, '') + '</code></pre>');
    return '\x00' + (blocks.length - 1) + '\x00';
  });
  text = text
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[\s(])\*([^*\n]+)\*/g, '$1<em>$2</em>');

  const lines = text.split('\n');
  let html = '', listTag = null, para = [];
  const flushPara = () => { if (para.length) { html += '<p>' + para.join('<br>') + '</p>'; para = []; } };
  const closeList = () => { if (listTag) { html += '</' + listTag + '>'; listTag = null; } };
  for (const line of lines) {
    const bullet = line.match(/^\s*[-*]\s+(.*)/);
    const numbered = line.match(/^\s*\d+\.\s+(.*)/);
    if (bullet || numbered) {
      flushPara();
      const tag = numbered ? 'ol' : 'ul';
      if (listTag !== tag) { closeList(); html += '<' + tag + '>'; listTag = tag; }
      html += '<li>' + (bullet ? bullet[1] : numbered[1]) + '</li>';
    } else if (line.trim() === '') {
      closeList(); flushPara();
    } else {
      closeList(); para.push(line);
    }
  }
  closeList(); flushPara();
  return html.replace(/\x00(\d+)\x00/g, (_, i) => blocks[i]);
}

// --- sidebar: new chat, history list, loading/deleting past conversations ---
const appEl = document.getElementById('app');
const menuBtn = document.getElementById('menu');
const scrim = document.getElementById('scrim');
const historyEl = document.getElementById('history');
const newChatBtn = document.getElementById('newchat');
let currentId = null;

function setSidebarOpen(open) {
  appEl.classList.toggle('sidebar-open', open);
  menuBtn.setAttribute('aria-expanded', String(open));
}
menuBtn.addEventListener('click', () => setSidebarOpen(!appEl.classList.contains('sidebar-open')));
scrim.addEventListener('click', () => setSidebarOpen(false));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setSidebarOpen(false); });

function renderHistoryList(items) {
  historyEl.innerHTML = '';
  for (const c of items) {
    const row = document.createElement('div');
    row.className = 'history-item' + (c.id === currentId ? ' active' : '');
    const titleBtn = document.createElement('button');
    titleBtn.className = 'title'; titleBtn.type = 'button'; titleBtn.textContent = c.title;
    titleBtn.addEventListener('click', () => loadConversation(c.id));
    const delBtn = document.createElement('button');
    delBtn.className = 'del'; delBtn.type = 'button'; delBtn.setAttribute('aria-label', 'Delete conversation');
    delBtn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" ' +
      'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0-1 14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2L4 6"/></svg>';
    delBtn.addEventListener('click', (e) => { e.stopPropagation(); deleteConversation(c.id); });
    row.appendChild(titleBtn);
    row.appendChild(delBtn);
    historyEl.appendChild(row);
  }
}

async function refreshHistory() {
  try {
    const res = await fetch('/api/conversations');
    const data = await res.json();
    renderHistoryList(data.conversations || []);
  } catch (e) {
    // History is a convenience on top of chatting, not required for it --
    // a failed refresh just means a stale sidebar, nothing more.
  }
}

async function loadConversation(id) {
  try {
    const res = await fetch('/api/conversations/' + encodeURIComponent(id));
    if (!res.ok) return;
    const conv = await res.json();
    currentId = conv.id;
    log.innerHTML = '';
    let lastQuestion = '';
    for (const m of conv.messages) {
      if (m.role === 'user') {
        lastQuestion = m.content;
        const b = addTurn('user'); b.textContent = m.content;
        if (m.attachment_name) {
          const tag = document.createElement('div'); tag.className = 'attach-tag';
          tag.textContent = '📎 ' + m.attachment_name;
          b.appendChild(tag);
        }
      } else {
        const el = addTurn('assistant');
        el.innerHTML = renderMarkdown(m.content);
        appendMeta(el, m.tokens, m.elapsed);
        appendSources(el, m.sources);
        // Don't re-offer under a reply that's already the web-informed one.
        if (!m.web_search) appendWebOffer(el, lastQuestion, !!m.use_rag);
      }
    }
    refreshHistory();
  } catch (e) {
    // same as above -- leave the current view as-is rather than erroring
  }
  setSidebarOpen(false);
}

async function deleteConversation(id) {
  try {
    await fetch('/api/conversations/' + encodeURIComponent(id), { method: 'DELETE' });
  } catch (e) {}
  if (id === currentId) { currentId = null; log.innerHTML = ''; }
  refreshHistory();
}

newChatBtn.addEventListener('click', () => {
  currentId = null;
  log.innerHTML = '';
  setSidebarOpen(false);
  qbox.focus();
});

// Shared between a live reply and a reloaded conversation from the sidebar.
function appendSources(el, sources) {
  const uniq = sources ? [...new Map(sources.map(s => [(s.kind || 'notes') + ':' + s.source, s])).values()] : [];
  if (!uniq.length) return;
  const notes = uniq.filter(s => s.kind !== 'web');
  const web = uniq.filter(s => s.kind === 'web');
  const det = document.createElement('details');
  det.className = 'sources';
  const sum = document.createElement('summary');
  const bits = [];
  if (notes.length) bits.push(notes.length === 1 ? '1 note' : notes.length + ' notes');
  if (web.length) bits.push(web.length === 1 ? '1 web result' : web.length + ' web results');
  sum.textContent = bits.join(' · ');
  det.appendChild(sum);
  for (const s of uniq) {
    const item = document.createElement('div'); item.className = 'source-item';
    const name = document.createElement('div'); name.className = 'source-name';
    const label = (s.kind === 'web' ? '🌐 ' : '') + s.source;
    if (s.link) {
      const a = document.createElement('a'); a.href = s.link; a.target = '_blank';
      a.rel = 'noopener noreferrer'; a.textContent = label;
      name.appendChild(a);
    } else {
      name.textContent = label;
    }
    const snip = document.createElement('div'); snip.className = 'source-snip'; snip.textContent = s.text;
    item.appendChild(name); item.appendChild(snip);
    det.appendChild(item);
  }
  el.appendChild(det);
}

// Token/time line under a reply -- only drawn when the server actually sent
// numbers (older saved conversations, from before this feature, won't have any).
function appendMeta(el, tokens, elapsed) {
  const bits = [];
  if (tokens && (tokens.prompt_tokens != null || tokens.completion_tokens != null)) {
    bits.push(`${tokens.prompt_tokens ?? '?'}+${tokens.completion_tokens ?? '?'} tok`);
  }
  if (elapsed != null) bits.push(elapsed + 's');
  if (!bits.length) return;
  const div = document.createElement('div');
  div.className = 'meta';
  div.textContent = bits.join(' · ');
  el.appendChild(div);
}

function addTurn(role) {
  const turn = document.createElement('div');
  turn.className = 'turn ' + role;
  const inner = document.createElement('div');
  inner.className = role === 'user' ? 'bubble' : 'content';
  turn.appendChild(inner);
  log.appendChild(turn);
  turn.scrollIntoView({ behavior: 'smooth', block: 'end' });
  return inner;
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const question = qbox.value.trim();
  if (!question) return;

  const useRag = document.getElementById('userag').checked;
  const pendingAttachment = attachedFile;
  const userBubble = addTurn('user');
  userBubble.textContent = question;
  if (pendingAttachment) {
    const tag = document.createElement('div'); tag.className = 'attach-tag';
    tag.textContent = '📎 ' + pendingAttachment.name;
    userBubble.appendChild(tag);
  }
  qbox.value = '';
  autoresize();
  attachedFile = null; fileInput.value = ''; renderChip(); // attachments are per-question, not reused
  sendBtn.disabled = true;

  const reply = addTurn('assistant');
  const stop = startProcessing(reply, useRag ? ['Searching your notes…', 'Thinking…'] : ['Thinking…']);

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: question,
        model: sel.value,
        use_rag: useRag,
        conversation_id: currentId,
        attachment: pendingAttachment,
      }),
    });
    const data = await res.json();
    stop();
    if (!res.ok) {
      reply.className = 'content err';
      reply.textContent = data.error || ('HTTP ' + res.status);
    } else {
      reply.innerHTML = renderMarkdown(data.reply);
      appendMeta(reply, data.tokens, data.elapsed);
      appendSources(reply, data.sources);
      appendWebOffer(reply, question, useRag);
      currentId = data.conversation_id;
      refreshHistory();
    }
  } catch (err) {
    stop();
    reply.className = 'content err';
    reply.textContent = 'Request failed: ' + err;
  } finally {
    sendBtn.disabled = false;
    reply.closest('.turn').scrollIntoView({ behavior: 'smooth', block: 'end' });
    qbox.focus();
  }
});

refreshHistory();
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.replace("__MODELS__", json.dumps(MODELS)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/google_status":
            api_key, _cx = read_google_key()
            self._send_json(200, {"configured": bool(api_key)})
        elif self.path == "/api/conversations":
            # The sidebar list: id/title/updated only, not the full message
            # bodies -- those are fetched one conversation at a time, on demand.
            data = load_history()
            items = [{"id": c["id"], "title": c["title"] or "New chat", "updated": c["updated"]}
                      for c in data["conversations"]]
            items.sort(key=lambda c: -c["updated"])
            self._send_json(200, {"conversations": items})
        elif self.path.startswith("/api/conversations/"):
            cid = self.path[len("/api/conversations/"):]
            conv = find_conversation(load_history(), cid)
            if conv is None:
                self._send_json(404, {"error": "Conversation not found."})
            else:
                self._send_json(200, conv)
        else:
            self.send_response(404)
            self.end_headers()

    def do_DELETE(self):
        if not self.path.startswith("/api/conversations/"):
            self.send_response(404)
            self.end_headers()
            return
        cid = self.path[len("/api/conversations/"):]
        with _history_lock:
            data = load_history()
            kept = [c for c in data["conversations"] if c["id"] != cid]
            if len(kept) == len(data["conversations"]):
                return self._send_json(404, {"error": "Conversation not found."})
            data["conversations"] = kept
            save_history(data)
        self._send_json(200, {"ok": True})

    def do_POST(self):
        if self.path != "/api/chat":
            self.send_response(404)
            self.end_headers()
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length))
            question = (req.get("question") or "").strip()
            if not question:
                return self._send_json(400, {"error": "Empty question."})
            model = req.get("model") or (MODELS[0] if MODELS else "")
            if not model:
                return self._send_json(400, {"error": "No model selected, and none installed."})
            use_rag = bool(req.get("use_rag"))
            want_web = bool(req.get("web_search"))
            # Set when this call is the "Also check Google?" follow-up to an
            # answer already shown and saved -- it adds one more assistant
            # message to the same conversation instead of a new question+answer pair.
            append_only = bool(req.get("append_only"))
            cid = req.get("conversation_id") or None
            key = rag.read_key()

            attachment = req.get("attachment") or None
            if not (isinstance(attachment, dict) and attachment.get("name") and attachment.get("content")):
                attachment = None
            elif len(attachment["content"]) > MAX_ATTACH_CHARS:
                attachment = {"name": attachment["name"],
                              "content": attachment["content"][:MAX_ATTACH_CHARS] + "\n...[truncated]"}

            note_matches = []
            sources = []
            if use_rag:
                note_matches = rag.retrieve(question, 3, key)
                sources += [{"source": r["source"], "text": r["text"][:200]} for r in note_matches]

            web_results = []
            if want_web:
                api_key, cx = read_google_key()
                if not api_key:
                    raise SystemExit(
                        f"Web search isn't set up yet. Add your API key and search-engine id, "
                        f"one per line, to {GOOGLE_KEY_FILE} -- see the README.")
                web_results = google_search(question, api_key, cx)
                sources += [{"source": r["title"] or r["link"], "text": r["snippet"],
                             "kind": "web", "link": r["link"]} for r in web_results]

            content = build_combined_prompt(question, note_matches, web_results, attachment)

            t0 = time.monotonic()
            body = {"model": model, "max_tokens": 400,
                     "messages": [{"role": "user", "content": content}]}
            out = rag.post(rag.CHAT_URL, "/v1/chat/completions", body, key)
            elapsed = round(time.monotonic() - t0, 1)
            reply = out["choices"][0]["message"]["content"]
            tokens = out.get("usage") or {}

            with _history_lock:
                data = load_history()
                conv = find_conversation(data, cid) if cid else None
                if conv is None:
                    conv = {"id": uuid.uuid4().hex[:12], "title": "", "updated": 0, "messages": []}
                    data["conversations"].append(conv)
                if not conv["title"]:
                    conv["title"] = make_title(question)
                if not append_only:
                    conv["messages"].append({"role": "user", "content": question,
                                              "attachment_name": attachment["name"] if attachment else None})
                conv["messages"].append({"role": "assistant", "content": reply, "sources": sources,
                                          "tokens": tokens, "elapsed": elapsed,
                                          "use_rag": use_rag, "web_search": want_web})
                conv["updated"] = time.time()
                save_history(data)

            self._send_json(200, {"reply": reply, "sources": sources, "tokens": tokens, "elapsed": elapsed,
                                   "conversation_id": conv["id"], "title": conv["title"]})
        except SystemExit as e:
            self._send_json(400, {"error": str(e)})
        except Exception as e:
            self._send_json(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"listening on http://0.0.0.0:{PORT}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
