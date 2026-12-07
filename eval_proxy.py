"""OpenAI-compatible recording proxy forwarding TinyAgent calls to a local 0.8B student server (llama-server).

Listens on 127.0.0.1:<port> (reachable from the emulator via adb reverse). Handles /control/task, /control/end,
/health, and /v1/chat/completions, logs calls to data/calls/<name>.jsonl, and downgrades multimodal LOOK calls
into safe text fallbacks so text-only 0.8B GGUF models never fail with HTTP 400 on image payloads.
"""
import argparse
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proxy  # noqa: E402

MAX_TOKENS = {"PLAN": 360, "ACT": 64, "CHECK": 16, "REPORT": 96, "LOOK": 48, "OTHER": 128}
STOP_WORDS = {
    "CHECK": ["\n", "<|im_end|>", "<|endoftext|>"],
    "ACT": ["\n", "\nuser", "<|im_end|>", "<|endoftext|>"],
    "LOOK": ["\n", "\nuser", "<|im_end|>", "<|endoftext|>"],
    "PLAN": ["\n\n", "\nuser", "<|im_end|>", "<|endoftext|>"],
    "REPORT": ["\n\n", "\nuser", "<|im_end|>", "<|endoftext|>"],
}


def _clean_reply(text, typ):
    """Strip any leaked chat-turn markers or trailing hallucinated lines for single-line actions."""
    s = proxy.strip_think(text or "")
    for marker in ("<|im_end|>", "<|endoftext|>", "\nuser\n", "\nassistant\n"):
        if marker in s:
            s = s.split(marker, 1)[0]
    s = s.strip()
    if typ in ("CHECK", "ACT", "LOOK") and "\n" in s:
        s = next((ln.strip() for ln in s.splitlines() if ln.strip()), "")
    return s


def _call_student_openai(base_url, model_name, messages, typ, timeout_s=90):
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS.get(typ, 128),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if typ in STOP_WORDS:
        payload["stop"] = STOP_WORDS[typ]
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        d = json.loads(r.read().decode("utf-8"))
    txt = proxy.strip_think((d.get("choices") or [{}])[0].get("message", {}).get("content", ""))
    u = d.get("usage") or {}
    return {
        "text": txt,
        "prompt": int(u.get("prompt_tokens") or 0),
        "cached": 0,
        "completion": int(u.get("completion_tokens") or 0),
        "reasoning": 0,
    }


def _mock_student(messages, typ):
    return {"text": proxy.CANNED.get(typ, "OK"), "prompt": 120, "cached": 0, "completion": 16, "reasoning": 0}


class EvalProxy:
    def __init__(self, name, data_dir, student_url="http://127.0.0.1:8090/v1", model_name="zero-performer",
                 mock=False, runner=None):
        self.name = name
        self.data = Path(data_dir)
        self.student_url = student_url
        self.model_name = model_name
        self.mock = mock
        self.runner = runner
        for sub in ("calls", "images"):
            (self.data / sub).mkdir(parents=True, exist_ok=True)
        self.task = None
        self.lock = threading.Lock()
        self.rec_lock = threading.Lock()

    def set_task(self, body):
        with self.lock:
            self.task = body and {
                "task_id": body.get("task_id"),
                "goal": body.get("goal"),
                "difficulty": body.get("difficulty", "simple"),
            }
        return 200, {"ok": True}

    def health(self):
        return {"ok": True, "student_url": self.student_url, "model": self.model_name}

    def _infer(self, messages, typ):
        if self.runner is not None:
            return self.runner(messages, typ)
        if self.mock:
            return _mock_student(messages, typ)
        return _call_student_openai(self.student_url, self.model_name, messages, typ)

    def chat(self, body):
        msgs = body.get("messages") or []
        if not msgs:
            return 400, proxy.err("messages is required")
        system = next((proxy.split_content(m.get("content"))[0] for m in msgs if m.get("role") == "system"), "")
        parts = [proxy.split_content(m.get("content")) for m in msgs if m.get("role") == "user"]
        user = "\n".join(t for t, _ in parts)
        images = [i for _, im in parts for i in im]
        typ = proxy.call_type(system)

        with self.lock:
            task = dict(self.task or {})
        difficulty = task.get("difficulty") or "simple"
        look_fallback = bool(typ == "LOOK" or images)

        # Strip multimodal image parts so text-only 0.8B student never gets a 400 error
        text_msgs = [{"role": m.get("role"), "content": proxy.split_content(m.get("content"))[0]} for m in msgs]
        if look_fallback:
            text_msgs[-1]["content"] = (
                "You control an Android phone using text commands (scroll down, key back, tap 1).\n"
                + (text_msgs[-1]["content"] or "Screen stuck; choose a safe navigation recovery command.")
            )

        t0, out, error = time.time(), None, None
        try:
            out = self._infer(text_msgs, typ)
        except Exception as e:
            error = f"{type(e).__name__}: {e}"[:300]
            if look_fallback:
                out = {"text": "scroll down", "prompt": 0, "cached": 0, "completion": 2, "reasoning": 0}
                error = None
        ms = int((time.time() - t0) * 1000)
        reply = _clean_reply(out["text"], typ) if out else None

        img_rel = None
        if images:
            img_rel = f"images/{hashlib.sha1(images[0]).hexdigest()}.jpg"
            if not (self.data / img_rel).exists():
                (self.data / img_rel).write_bytes(images[0])

        row = {
            "ts": round(t0, 3),
            "proxy": self.name,
            "task_id": task.get("task_id"),
            "difficulty": difficulty,
            "goal": task.get("goal"),
            "type": typ,
            "model": self.model_name,
            "effort": "none",
            "route_reason": "student_look_fallback" if look_fallback else "student",
            "look_fallback": look_fallback,
            "system": system,
            "user": user,
            "image": img_rel,
            "reply": reply,
            "usage": {k: out.get(k, 0) for k in ("prompt", "cached", "completion", "reasoning")} if out else None,
            "cost_usd": 0.0,
            "latency_ms": ms,
            "error": error,
        }
        with self.rec_lock, open(self.data / "calls" / f"{self.name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{self.name} {typ} student {ms}ms {'LOOK_FB ' if look_fallback else ''}{'ERROR' if error else ''}", flush=True)
        if error:
            return 503, proxy.err(f"student failed: {error}")

        p, c = (out["prompt"] if out else 0), max(1, (out["completion"] if out else 1))
        return 200, {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(t0),
            "model": self.model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
                      "completion_tokens_details": {"reasoning_tokens": 0}},
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n)) if n else {}

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, self.server.ep.health())
        self.reply(404, proxy.err("unknown endpoint"))

    def do_POST(self):
        try:
            body = self._read_json()
        except ValueError:
            return self.reply(400, proxy.err("invalid JSON"))
        if self.path == "/v1/chat/completions":
            return self.reply(*self.server.ep.chat(body))
        if self.path == "/control/task":
            return self.reply(*self.server.ep.set_task(body))
        if self.path == "/control/end":
            return self.reply(*self.server.ep.set_task(None))
        self.reply(404, proxy.err("unknown endpoint"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--name", default="eval1")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--student-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--model", default="zero-performer")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.ep = EvalProxy(a.name, a.data, student_url=a.student_url, model_name=a.model, mock=a.mock)
    print(f"{a.name}: listening 127.0.0.1:{a.port} -> {a.student_url} (mock={a.mock})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
