# -*- coding: utf-8 -*-
"""
Lokales Web-Interface & OpenAI-API für dein 30,5B Qwen3-30B-A3B (3x3-Gitter Triton-Engine)
==========================================================================================
Läuft auf http://127.0.0.1:7861 (OpenAI-API: http://127.0.0.1:7861/v1/chat/completions).
- 34 Layer im RTX 4070 VRAM (~11,3 GB) + 14 Layer im Pinned RAM
- Sauberer Markdown-, Code-Block- (mit Kopieren-Button) & Formel-Renderer
- '+' Datei-Upload (.txt, .md, .py, .json, .csv, Code) direkt in den Kontext
- Echte Live-Metriken: Decode tok/s, Prefill tok/s, VRAM
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_qwen3_30b_live import MODEL_ID, Qwen3MoE3x3Engine

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Qwen3-30B-A3B · 3×3-Gitter Triton Engine</title>
<style>
  :root {
    --bg:#0b0f17; --panel:#121826; --panel2:#182133; --border:#253047;
    --text:#e6edf7; --muted:#93a4be; --accent:#7c3aed; --accent2:#38bdf8;
  }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font-family:Inter,Segoe UI,system-ui,sans-serif; height:100vh; display:flex; flex-direction:column; }
  header {
    display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap;
    padding:12px 18px; background:var(--panel); border-bottom:1px solid var(--border);
  }
  .brand { display:flex; align-items:center; gap:10px; font-weight:700; font-size:15px; }
  .badge { font-size:11px; padding:3px 8px; border-radius:999px; background:rgba(16,185,129,.18); color:#6ee7b7; border:1px solid rgba(16,185,129,.45); }
  .controls { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  input[type=number] {
    background:var(--panel2); color:var(--text); border:1px solid var(--border);
    border-radius:8px; padding:5px 8px; font-size:13px;
  }
  .stats { font-size:12px; color:var(--muted); }
  .stats b { color:var(--accent2); }
  main { flex:1; overflow-y:auto; padding:22px; display:flex; flex-direction:column; gap:14px; max-width:980px; width:100%; margin:0 auto; }
  .msg { padding:14px 16px; border-radius:14px; line-height:1.6; word-wrap:break-word; font-size:14.5px; }
  .msg.user { background:#1d283d; align-self:flex-end; max-width:82%; border:1px solid #2e3e5c; white-space:pre-wrap; }
  .msg.assistant { background:var(--panel); align-self:flex-start; max-width:92%; border:1px solid var(--border); }
  .msg.assistant h1,.msg.assistant h2,.msg.assistant h3 { margin:10px 0 6px; color:#f1f5f9; font-size:15.5px; }
  .msg.assistant p { margin:6px 0; }
  .msg.assistant ul,.msg.assistant ol { margin:6px 0 6px 20px; }
  .msg.assistant li { margin:3px 0; }
  .msg.assistant code { background:#0f172a; border:1px solid #26344d; padding:1px 5px; border-radius:5px; font-family:Consolas,monospace; font-size:13px; color:#7dd3fc; }
  .msg.assistant pre { position:relative; background:#090d16; border:1px solid #26344d; border-radius:10px; padding:12px; margin:8px 0; overflow-x:auto; }
  .msg.assistant pre code { background:none; border:none; padding:0; color:#e2e8f0; font-size:13px; display:block; white-space:pre; }
  .copy-btn { position:absolute; top:6px; right:8px; background:#1e293b; color:#cbd5e1; border:1px solid #334155; border-radius:6px; padding:2px 8px; font-size:11px; cursor:pointer; }
  .copy-btn:hover { background:#334155; color:#fff; }
  .math-block { background:#0f172a; border-left:3px solid var(--accent); padding:8px 12px; margin:8px 0; border-radius:6px; font-family:Cambria Math,Georgia,serif; font-size:15px; color:#e0e7ff; overflow-x:auto; }
  .meta { font-size:11.5px; color:var(--muted); margin-top:8px; }
  .composer-wrap { background:var(--panel); border-top:1px solid var(--border); padding:12px 18px; }
  .composer { max-width:980px; margin:0 auto; display:flex; flex-direction:column; gap:8px; }
  .attachments { display:flex; flex-wrap:wrap; gap:6px; }
  .chip { background:var(--panel2); border:1px solid var(--border); border-radius:999px; padding:3px 10px; font-size:12px; color:#bae6fd; display:flex; gap:6px; align-items:center; }
  .chip button { background:none; border:none; color:#f87171; cursor:pointer; font-weight:700; }
  .row { display:flex; gap:10px; align-items:flex-end; }
  .plus-btn {
    width:42px; height:42px; border-radius:10px; border:1px solid var(--border);
    background:var(--panel2); color:var(--text); font-size:22px; cursor:pointer; flex-shrink:0;
  }
  .plus-btn:hover { border-color:var(--accent2); color:var(--accent2); }
  textarea {
    flex:1; background:var(--panel2); color:var(--text); border:1px solid var(--border);
    border-radius:12px; padding:10px 14px; font-size:14.5px; font-family:inherit; resize:none; min-height:44px; max-height:180px;
  }
  textarea:focus { outline:none; border-color:var(--accent); }
  .send-btn {
    height:42px; padding:0 18px; border-radius:10px; border:none; cursor:pointer;
    background:linear-gradient(135deg,var(--accent),#2563eb); color:#fff; font-weight:600; font-size:14px;
  }
  .send-btn:disabled { opacity:.5; cursor:not-allowed; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>⚡ Qwen3-30B-A3B</span>
    <span class="badge">30,5B MoE · 128 Experten · Konrads 3×3-Gitter Triton (14,5 GB statt 61 GB)</span>
  </div>
  <div class="controls">
    <label style="font-size:12px;color:var(--muted)">Temp <input id="temp" type="number" step="0.05" min="0.1" max="1.5" value="0.55" style="width:60px"></label>
    <label style="font-size:12px;color:var(--muted)">MaxTok <input id="maxtok" type="number" step="32" min="32" max="1024" value="256" style="width:70px"></label>
    <button class="plus-btn" style="width:auto;padding:0 10px;font-size:12px" onclick="clearChat()">Neu</button>
  </div>
  <div class="stats" id="stats">Bereit · API: <b>/v1/chat/completions</b></div>
</header>

<main id="chat">
  <div class="msg assistant">Willkommen bei deinem lokal laufenden <b>Qwen3-30B-A3B (30,5 Mrd. Parameter, 128 Experten)</b> auf deiner <b>3×3-Gitter Triton Zero-Decompress Engine</b>!
Stelle beliebige Mathe-, Code-, Deutsch- oder Wissensfragen — oder lade mit <b>+</b> eine Datei direkt in den Kontext.</div>
</main>

<div class="composer-wrap">
  <div class="composer">
    <div class="attachments" id="attachments"></div>
    <div class="row">
      <input type="file" id="fileInput" multiple style="display:none" accept=".txt,.md,.py,.js,.ts,.json,.csv,.html,.css,.log,.c,.cpp,.h" />
      <button class="plus-btn" title="Datei anhängen" onclick="document.getElementById('fileInput').click()">+</button>
      <textarea id="prompt" rows="1" placeholder="Frage an dein 30,5B-MoE stellen... (Enter = Senden, Shift+Enter = Umbruch)"></textarea>
      <button class="send-btn" id="sendBtn" onclick="send()">Senden</button>
    </div>
  </div>
</div>

<script>
let history = [];
let files = [];

document.getElementById('fileInput').addEventListener('change', async (e) => {
  for (const f of e.target.files) {
    const text = await f.text();
    files.push({ name: f.name, content: text.slice(0, 24000) });
  }
  e.target.value = '';
  renderFiles();
});

function renderFiles() {
  document.getElementById('attachments').innerHTML = files.map((f, i) =>
    `<span class="chip">📄 ${f.name} (${f.content.length} Z.) <button onclick="files.splice(${i},1);renderFiles()">×</button></span>`
  ).join('');
}

function clearChat() { history = []; files = []; renderFiles(); document.getElementById('chat').innerHTML = ''; }
function escHtml(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function cleanLatex(expr) {
  return expr
    .replace(/\\text\{([^}]*)\}/g, '$1')
    .replace(/\\frac\{([^}]*)\}\{([^}]*)\}/g, '($1) / ($2)')
    .replace(/\\times/g, '×').replace(/\\cdot/g, '·').replace(/\\approx/g, '≈')
    .replace(/\\le/g, '≤').replace(/\\ge/g, '≥').replace(/\\sqrt\{([^}]*)\}/g, '√($1)')
    .replace(/\\,/g, ' ').replace(/\\;/g, ' ').replace(/\s+/g, ' ').trim();
}
function renderMarkdown(raw) {
  let codeBlocks = [];
  let s = raw.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><button class="copy-btn" onclick="navigator.clipboard.writeText(this.nextElementSibling.innerText);this.textContent='Kopiert!';setTimeout(()=>this.textContent='Kopieren',1200)">Kopieren</button><code>${escHtml(code.trimEnd())}</code></pre>`);
    return `@@CODE${idx}@@`;
  });
  let mathBlocks = [];
  s = s.replace(/\$\$([\s\S]*?)\$\$/g, (_, m) => {
    const idx = mathBlocks.length;
    mathBlocks.push(`<div class="math-block">${escHtml(cleanLatex(m))}</div>`);
    return `@@MATH${idx}@@`;
  });
  s = escHtml(s);
  s = s.replace(/\$([^$\n]+)\$/g, (_, m) => `<code>${cleanLatex(m)}</code>`);
  s = s.replace(/^###\s+(.+)$/gm, '<h3>$1</h3>');
  s = s.replace(/^##\s+(.+)$/gm, '<h2>$1</h2>');
  s = s.replace(/^#\s+(.+)$/gm, '<h1>$1</h1>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/^[-*]\s+(.+)$/gm, '<li>$1</li>');
  s = s.replace(/(<li>.*<\/li>\n?)+/g, m => `<ul>${m}</ul>`);
  s = s.replace(/\n{2,}/g, '</p><p>').replace(/\n/g, '<br>');
  s = `<p>${s}</p>`;
  codeBlocks.forEach((b, i) => { s = s.replace(`@@CODE${i}@@`, b); });
  mathBlocks.forEach((b, i) => { s = s.replace(`@@MATH${i}@@`, b); });
  return s;
}

function addMsg(role, text, meta='') {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (role === 'assistant') div.innerHTML = renderMarkdown(text);
  else div.textContent = text;
  if (meta) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.textContent = meta;
    div.appendChild(m);
  }
  const chat = document.getElementById('chat');
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

const promptBox = document.getElementById('prompt');
promptBox.addEventListener('input', () => {
  promptBox.style.height = 'auto';
  promptBox.style.height = Math.min(promptBox.scrollHeight, 180) + 'px';
});
promptBox.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});

async function send() {
  const box = document.getElementById('prompt');
  const btn = document.getElementById('sendBtn');
  let text = box.value.trim();
  if (!text && files.length === 0) return;
  let fullPrompt = text;
  if (files.length > 0) {
    fullPrompt = files.map(f => `[Datei: ${f.name}]\n${f.content}`).join('\n\n') + '\n\n' + (text || 'Fasse den Inhalt zusammen.');
  }
  addMsg('user', text || ('Dateien: ' + files.map(f => f.name).join(', ')));
  box.value = ''; box.style.height = '44px';
  files = []; renderFiles();

  history.push({ role: 'user', content: fullPrompt });
  btn.disabled = true;
  const placeholder = addMsg('assistant', '⏳ 30,5B-MoE rechnet (Top-8 von 128 Experten pro Layer)...');
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        messages: history,
        temperature: parseFloat(document.getElementById('temp').value),
        max_tokens: parseInt(document.getElementById('maxtok').value, 10),
      })
    });
    const data = await res.json();
    placeholder.remove();
    const reply = data.reply || ('Fehler: ' + (data.error || 'Unbekannt'));
    addMsg('assistant', reply, data.meta || '');
    if (data.reply) history.push({ role: 'assistant', content: data.reply });
    if (data.stats) document.getElementById('stats').innerHTML = data.stats;
  } catch (err) {
    placeholder.textContent = 'Verbindungsfehler: ' + err;
  } finally {
    btn.disabled = false; box.focus();
  }
}
</script>
</body>
</html>
"""

ENGINE = None
TOK = None
LOCK = threading.Lock()


@torch.no_grad()
def chat_generate(messages, temperature=0.55, max_tokens=256):
    with LOCK:
        txt = TOK.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = TOK.encode(txt, add_special_tokens=False)
        kv_cache = [None] * 48

        t_pre = time.time()
        for p, tid in enumerate(ids):
            logits = ENGINE.forward_token(tid, p, kv_cache)
        dt_pre = max(time.time() - t_pre, 1e-3)

        gen = []
        t_dec = time.time()
        pos = len(ids)
        for _ in range(max_tokens):
            lf = logits.float() / max(temperature, 0.05)
            v, ix = torch.topk(lf, 40)
            probs = F.softmax(v, dim=-1)
            nxt = ix[torch.multinomial(probs, 1)].item()
            if nxt == TOK.eos_token_id:
                break
            gen.append(nxt)
            logits = ENGINE.forward_token(nxt, pos, kv_cache)
            pos += 1
        dt_dec = max(time.time() - t_dec, 1e-3)
        ans = TOK.decode(gen, skip_special_tokens=True).strip()
        vram = torch.cuda.memory_allocated() / 1e9
        dec_tps = len(gen) / dt_dec
        pre_tps = len(ids) / dt_pre
        meta = f"⚡ Qwen3-30B-A3B (3×3-Gitter Triton) · {len(gen)} Tok ({dec_tps:.1f} tok/s) · Kontext: {len(ids)} Tok · VRAM: {vram:.2f} GB"
        stats = f"<b>{dec_tps:.1f} tok/s</b> Decode · <b>{pre_tps:.1f} tok/s</b> Prefill · VRAM: <b>{vram:.2f} GB</b>"
        return ans, meta, stats, len(ids), len(gen)


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/models":
            self._send_json(200, {"data": [{"id": "qwen3-30b-a3b-grid3x3", "object": "model"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/api/chat":
            reply, meta, stats, _, _ = chat_generate(
                data.get("messages", []),
                temperature=float(data.get("temperature", 0.55)),
                max_tokens=int(data.get("max_tokens", 256)),
            )
            self._send_json(200, {"reply": reply, "meta": meta, "stats": stats})
        elif self.path == "/v1/chat/completions":
            reply, _, _, in_len, n_gen = chat_generate(
                data.get("messages", []),
                temperature=float(data.get("temperature", 0.55)),
                max_tokens=int(data.get("max_tokens", 256)),
            )
            self._send_json(200, {
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "model": data.get("model", "qwen3-30b-a3b-grid3x3"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": in_len, "completion_tokens": n_gen, "total_tokens": in_len + n_gen},
            })
        else:
            self.send_error(404)

    def log_message(self, fmt, *args):
        pass


def main():
    global ENGINE, TOK
    os.environ["HF_HUB_OFFLINE"] = "1"
    TOK = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    ENGINE = Qwen3MoE3x3Engine(vram_layers=32)  # ~10,7 GB VRAM -> sicher Luft für Browser & Discord!
    port = 7861
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"\n🚀 Qwen3-30B-A3B (3x3-Gitter Triton) UI läuft auf: http://127.0.0.1:{port}")
    print(f"   OpenAI-API für Agents:                         http://127.0.0.1:{port}/v1/chat/completions\n")
    srv.serve_forever()


if __name__ == "__main__":
    main()
