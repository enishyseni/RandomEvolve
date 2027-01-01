#!/usr/bin/env python3
"""Chat with a local model in the browser.

Usage: .venv/bin/python chat_web.py [model folder] [port]
Then open http://localhost:8765. Only this computer can reach the page.
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path = sys.argv[1] if len(sys.argv) > 1 else "tiny"
port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
MAX_BODY = 64_000
MAX_PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 80

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RandomEvolve chat</title>
<style>
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 720px; height: 100dvh; padding: 16px;
       display: flex; flex-direction: column; gap: 12px;
       font: 16px/1.5 system-ui, sans-serif; }
h1 { font-size: 18px; margin: 0; }
p { margin: 0; opacity: .7; font-size: 14px; }
#log { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 8px; }
.msg { max-width: 85%; padding: 8px 12px; border-radius: 12px;
       white-space: pre-wrap; overflow-wrap: anywhere;
       background: color-mix(in srgb, CanvasText 10%, Canvas); }
.you { align-self: flex-end; background: #2459c4; color: #fff; }
.bot { align-self: flex-start; }
.error { align-self: flex-start; color: #c62828; }
form { display: flex; gap: 8px; }
input, button { font: inherit; padding: 10px 12px; border-radius: 8px;
                border: 1px solid GrayText; }
input { flex: 1; min-width: 0; }
</style></head><body>
<h1>RandomEvolve chat</h1>
<p>Each message is answered on its own. An untrained model replies with random characters.</p>
<div id="log" role="log" aria-live="polite"></div>
<form id="form"><input id="text" aria-label="Message" placeholder="Type a message"
 autocomplete="off" required autofocus><button id="send">Send</button></form>
<script>
const log = document.getElementById("log"), text = document.getElementById("text");
const send = document.getElementById("send");
function add(kind, content) {
  const el = document.createElement("div");
  el.className = "msg " + kind;
  el.textContent = content;
  log.append(el);
  log.scrollTop = log.scrollHeight;
  return el;
}
document.getElementById("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = text.value;
  if (!prompt.trim() || send.disabled) return;
  add("you", prompt);
  text.value = "";
  send.disabled = true;
  const reply = add("bot", "Generating...");
  try {
    const res = await fetch("/generate", { method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error);
    reply.textContent = data.reply || "(empty reply)";
  } catch (err) {
    reply.className = "msg error";
    reply.textContent = "Could not get a reply: " + err.message;
  }
  log.scrollTop = log.scrollHeight;
  send.disabled = false;
  text.focus();
});
</script></body></html>"""

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()
lock = threading.Lock()                 # one generation at a time


def generate(prompt):
    ids = tok(prompt, return_tensors="pt").input_ids[:, -MAX_PROMPT_TOKENS:].to(device)
    with lock, torch.inference_mode():
        out = model.generate(ids, attention_mask=torch.ones_like(ids),
                             max_new_tokens=MAX_NEW_TOKENS, do_sample=True)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        data = (body if isinstance(body, str) else json.dumps(body)).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local_host(self):
        # refuse other host names, so websites cannot reach this server
        if self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}"):
            return True
        self.reply(403, {"error": "open this page on localhost"})
        return False

    def do_GET(self):
        if not self.local_host():
            return
        if self.path == "/":
            self.reply(200, PAGE, "text/html")
        else:
            self.reply(404, {"error": "not found"})

    def do_POST(self):
        if not self.local_host():
            return
        if self.path != "/generate":
            return self.reply(404, {"error": "not found"})
        if self.headers.get("Content-Type") != "application/json":
            return self.reply(415, {"error": "send JSON"})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= MAX_BODY:
                return self.reply(413, {"error": "message is empty or too long"})
            prompt = json.loads(self.rfile.read(size))["prompt"]
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.reply(400, {"error": "send a non-empty prompt"})
        try:
            answer = generate(prompt)
        except Exception as err:
            self.log_error("generation failed: %r", err)
            return self.reply(500, {"error": "generation failed, see the terminal"})
        self.reply(200, {"reply": answer})


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"{path} on {device}: open http://localhost:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
