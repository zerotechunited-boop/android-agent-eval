"""OpenAI-compatible recording proxy between the unchanged TinyAgent app and the Azure teacher models.

One process per emulator:  python proxy.py --port 8081 --name emu1 [--mock]
In the app, Base URL = http://10.0.2.2:<port>/v1 (10.0.2.2 is the host's loopback seen from the emulator).
Each call is routed to Luna or Terra (README.md, "Routing"), recorded to data/calls/<name>.jsonl and charged
against a USD budget shared by every proxy on the host (data/spend.json). Reasoning text is never saved or returned.
"""
import argparse, base64, hashlib, json, os, random, re, sys, threading, time, uuid
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEVELS = ["none", "low", "medium", "high", "xhigh"]
TYPES = [("You plan phone tasks", "PLAN"), ("You control an Android phone", "ACT"), ("Is the step done?", "CHECK"),
         ("Tell the user the result", "REPORT"), ("This is a phone screenshot", "LOOK")]
ESCALATE = ("screen unchanged", "failed", "back to an earlier screen")
CANNED = {"PLAN": "open Clock => Clock is open", "ACT": "tap 1", "CHECK": "Y", "REPORT": "Done.", "LOOK": "tap 1", "OTHER": "OK"}
DEFAULTS = {"LUNA_MODEL": "gpt-6-luna", "TERRA_MODEL": "gpt-6.1-terra", "LUNA_PRICE": "0.10,0.50", "TERRA_PRICE": "1.00,5.00",
            "LUNA_PLAN_EFFORT": "medium", "LUNA_ACT_EFFORT": "none", "TERRA_PLAN_EFFORT": "medium",
            "TERRA_ACT_EFFORT": "low", "TERRA_LOOK_EFFORT": "low", "BUDGET_USD": "2"}
IMAGE_TOKENS = 1500  # worst-case input tokens per image when reserving budget
DEDUPE_S = 14400  # reuse exact non-PLAN answers for 4 hours (covers a full job) at $0 upstream cost
MAX_CACHE = 4096
DOWN_S = 1800  # after a "DeploymentNotFound", calls routed to that model go to the other one for this long
MODELS, PRICES = {"luna": "LUNA_MODEL", "terra": "TERRA_MODEL"}, {"luna": "LUNA_PRICE", "terra": "TERRA_PRICE"}


class UpstreamError(Exception):
    """An upstream failure. status 0 means timeout or connection error."""
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class BudgetError(Exception):
    """The shared budget is used up (data/STOP exists or this call would pass BUDGET_USD)."""


def quota_exhausted(e):
    """True when an upstream failure means depleted credit, disabled key/subscription, or billing quota exhaustion."""
    msg = str(e).lower()
    if e.status in (401, 402, 403):
        return True
    rate_limited = ("rate limit" in msg or "requests per" in msg or "tokens per" in msg
                    or "retry after" in msg or "please retry" in msg)
    if e.status == 429:
        if rate_limited:
            return False
        return any(w in msg for w in ("insufficient_quota", "quota", "credit", "billing", "exceeded", "hard limit"))
    return any(w in msg for w in ("insufficient_quota", "out of credit", "billing", "subscription", "disabled"))


def load_env(path):
    env = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def call_type(system):
    return next((t for prefix, t in TYPES if system.startswith(prefix)), "OTHER")


def split_content(content):
    """Message content (a string or a list of parts) -> (text, [jpeg bytes])."""
    if isinstance(content, str):
        return content, []
    texts, images = [], []
    for p in content or []:
        if p.get("type") == "text":
            texts.append(p.get("text") or "")
        elif p.get("type") == "image_url":
            url = (p.get("image_url") or {}).get("url", "")
            if url.startswith("data:") and "," in url:
                images.append(base64.b64decode(url.split(",", 1)[1]))
    return "\n".join(texts), images


def field(text, name):
    """The value of a 'Name: value' line in the app's user message, or ''."""
    return next((l[len(name) + 1:].strip() for l in text.splitlines() if l.startswith(name + ":")), "")


def route(cfg, typ, user, difficulty):
    """-> (which model: 'luna' or 'terra', reasoning effort, reason)."""
    if typ == "PLAN":
        if "stuck at" in field(user, "Facts").lower():
            return "terra", cfg("TERRA_STUCK_EFFORT") or cfg("TERRA_PLAN_EFFORT"), "replan"
        if difficulty in ("moderate", "hard"):
            return "terra", cfg("TERRA_PLAN_EFFORT"), f"{difficulty} task"
        return "luna", cfg("LUNA_PLAN_EFFORT"), "plan"
    if typ == "ACT":
        last = field(user, "Last")
        if last.startswith("ERR") or any(p in last.lower() for p in ESCALATE):
            return "terra", cfg("TERRA_STUCK_EFFORT") or cfg("TERRA_ACT_EFFORT"), "escalated"
        if str(cfg("TERRA_ALL_ACT")).lower() in ("1", "true", "yes"):
            return "terra", cfg("TERRA_ACT_EFFORT"), "terra act"
        return "luna", cfg("LUNA_ACT_EFFORT"), "act"
    if typ == "LOOK":
        return "terra", cfg("TERRA_LOOK_EFFORT"), "look"
    return "luna", cfg("LUNA_ACT_EFFORT"), typ.lower()


def strip_think(s):
    s = re.sub(r"<think>.*?</think>", "", s or "", flags=re.S).split("<think>")[0]  # unclosed <think>: drop the rest
    return s.rsplit("</think>", 1)[-1].strip()


def cost(price, tokens_in, tokens_out, cached=0):
    """price = "in,out" USD per 1M tokens (cached input tokens get a 75% Azure prompt-cache discount)."""
    price = [float(x) for x in price.split(",")]
    uncached = max(0, tokens_in - cached)
    return ((uncached + cached * 0.25) * price[0] + tokens_out * price[1]) / 1e6


def err(message):
    return {"error": {"message": message, "type": "proxy_error"}}


def mock_upstream(call):
    """--mock: no network, canned reply by call type, fake usage."""
    return {"text": CANNED[call["type"]], "prompt": 120, "cached": 0, "completion": 30, "reasoning": 20}


@contextmanager
def file_lock(path, stale_s=30.0):
    """Cross-process lock: whoever creates the file holds it. A lock older than stale_s is from a dead process.
    On Windows, creating the file while another process is deleting it raises PermissionError: wait and retry too
    (a PermissionError that lasts longer than stale_s is real and is raised)."""
    denied_since = None
    while True:
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except (FileExistsError, PermissionError) as x:
            if isinstance(x, PermissionError):
                denied_since = denied_since or time.time()
                if time.time() - denied_since > stale_s:
                    raise
            else:
                denied_since = None
            with suppress(OSError):
                if time.time() - os.path.getmtime(path) > stale_s:
                    os.remove(path)
                    continue
            time.sleep(0.02)
    try:
        yield
    finally:
        with suppress(OSError):
            os.remove(path)


class Budget:
    """data/spend.json = {"spent_usd": x, "reserved": {id: [usd, time]}}, shared by all proxies on the host."""
    def __init__(self, data, limit):
        self.path, self.lock, self.stop, self.limit = data / "spend.json", data / "spend.lock", data / "STOP", limit

    def _read(self):  # call with the lock held
        try:
            s = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            s = {}
        return {"spent_usd": s.get("spent_usd", 0.0), "reserved": s.get("reserved", {})}

    def _write(self, s):  # atomic replace, so a crash never leaves half a file
        tmp = self.path.with_name(f"spend.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(s), "utf-8")
        os.replace(tmp, self.path)

    def stopped(self):
        return self.stop.exists()

    def spent(self):
        with file_lock(self.lock):
            return self._read()["spent_usd"]

    def reserve(self, usd):
        """Reserve a worst-case cost -> reservation id, or None (and data/STOP) when the budget would be exceeded."""
        with file_lock(self.lock):
            s, now, rid = self._read(), time.time(), uuid.uuid4().hex
            s["reserved"] = {k: v for k, v in s["reserved"].items() if now - v[1] < 900}  # forget crashed processes
            if s["spent_usd"] + sum(v[0] for v in s["reserved"].values()) + usd > self.limit:
                self.stop.touch()
                return None
            s["reserved"][rid] = [usd, now]
            self._write(s)
            return rid

    def settle(self, rid, usd):
        with file_lock(self.lock):
            s = self._read()
            s["reserved"].pop(rid, None)
            s["spent_usd"] += usd
            self._write(s)


class Proxy:
    def __init__(self, name, data_dir, env, upstream=None, waits=(2, 5, 15, 30)):
        self.name, self.data, self.env, self.waits = name, Path(data_dir), env, waits
        for sub in ("calls", "images"):
            (self.data / sub).mkdir(parents=True, exist_ok=True)
        self.budget = Budget(self.data, float(self.cfg("BUDGET_USD")))
        self.upstream = upstream or self.azure  # swappable: call dict -> {text, prompt, cached, completion, reasoning}
        self.password = env.get("GOOGLE_TEST_PASSWORD", "")
        self.task = None
        self.lock = threading.Lock()  # task, dedupe table, learned efforts, clients
        self.rec_lock = threading.Lock()
        self.recent = {}  # request hash -> [Event, (status, body), finish time of a success]
        self.cache_meta = {}  # request hash -> {"task_id": tid, "row": recorded dict} for cross-task $0 reuse
        self.rejected = set()  # (model, effort) pairs a model refused
        self.clients = {}
        self.down = {}  # 'luna'/'terra' -> time until which its deployment counts as missing
        self.using_backup_luna = False

    def cfg(self, key):
        return self.env.get(key) or DEFAULTS.get(key, "")

    def red(self, s):
        return s.replace(self.password, "<password>") if self.password and isinstance(s, str) else s

    def set_task(self, body):
        """POST /control/task with a body, POST /control/end with None."""
        if body and body.get("difficulty", "simple") not in ("simple", "moderate", "hard"):
            return 400, err("difficulty must be simple, moderate or hard")
        with self.lock:
            self.task = body and {"task_id": body.get("task_id"), "goal": body.get("goal"),
                                  "difficulty": body.get("difficulty", "simple")}
        return 200, {"ok": True}

    def health(self):
        return {"ok": True, "spent_usd": round(self.budget.spent(), 6), "budget_usd": self.budget.limit, "stopped": self.budget.stopped()}

    def max_price(self):  # reservations use the dearer model, since a call may fall back to it
        return max((self.cfg(k) for k in ("LUNA_PRICE", "TERRA_PRICE")), key=lambda p: cost(p, 1, 1))

    def _fallback_effort(self, call, which, effort):
        if which == "luna" and call.get("reason") in ("replan", "escalated", "hard task") and self.cfg("TERRA_FALLBACK_STUCK_EFFORT"):
            return self.cfg("TERRA_FALLBACK_STUCK_EFFORT")
        return effort

    def call_routed(self, call):
        """call_upstream on call["which"] ('luna' or 'terra'), failing over to backup Luna or the other model on
        DeploymentNotFound / exhausted credits / auth / persistent 429. -> (reply dict, model used, its price)."""
        which, effort = call["which"], call["effort"]
        with self.lock:
            if time.time() < self.down.get(which, 0):
                which = "terra" if which == "luna" else "luna"
                effort = self._fallback_effort(call, which, effort)
        for _ in range(3):
            with self.lock:
                backup_snapshot = self.using_backup_luna if which == "luna" else False
            call.update(which=which, model=self.cfg(MODELS[which]), effort=effort, using_backup=backup_snapshot)
            try:
                return self.call_upstream(call), call["model"], self.cfg(PRICES[which])
            except UpstreamError as e:
                missing = e.status == 404 and "DeploymentNotFound" in str(e)
                dead = missing or e.status in (401, 402, 403) or quota_exhausted(e)
                if not dead:
                    raise
                if which == "luna":
                    has_backup = bool(self.env.get("BACKUP_LUNA_BASE_URL")) and bool(self.env.get("BACKUP_LUNA_API_KEY"))
                    if has_backup and not backup_snapshot:
                        with self.lock:
                            first = not self.using_backup_luna
                            self.using_backup_luna = True
                        if first:
                            print(f"{self.name} luna: primary failed ({e.status}), switching to backup endpoint", flush=True)
                        continue
                with self.lock:
                    if time.time() < self.down.get("terra" if which == "luna" else "luna", 0):
                        raise
                    self.down[which] = time.time() + (DOWN_S if missing else 86400)
                print(f"{self.name} {call['model']}: {'deployment not found' if missing else f'unavailable ({e.status})'}, "
                      f"using the other model", flush=True)
                which = "terra" if which == "luna" else "luna"
                effort = self._fallback_effort(call, which, effort)
        raise UpstreamError(503, "all model endpoints exhausted")

    def teacher(self, messages, model=None, effort="low", max_tokens=8000):
        """One budgeted call outside the app loop (goal writing, judging) -> visible reply text. Not recorded in calls/.
        Raises BudgetError or UpstreamError."""
        which = "terra" if model and model == self.cfg("TERRA_MODEL") else "luna"
        rid = None if self.budget.stopped() else self.budget.reserve(cost(self.max_price(), len(json.dumps(messages)) / 3.5, max_tokens))
        if rid is None:
            raise BudgetError("budget reached")
        usd = 0.0
        try:
            out, _, price = self.call_routed({"type": "OTHER", "which": which, "effort": effort, "max_tokens": max_tokens,
                                              "messages": messages})
            usd = cost(price, out["prompt"], out["completion"], out.get("cached", 0))
        finally:
            self.budget.settle(rid, usd)
        return strip_think(out["text"])

    def azure(self, call):
        import openai
        # Endpoint by the model actually called (a fallback may switch it): LUNA_* / TERRA_* override AZURE_*.
        terra = call["model"] == self.env.get("TERRA_MODEL", "gpt-6.1-terra")
        p = "TERRA_" if terra else "LUNA_"
        with self.lock:
            backup = (not terra) and call.get("using_backup", self.using_backup_luna)
        if backup and self.env.get("BACKUP_LUNA_BASE_URL") and self.env.get("BACKUP_LUNA_API_KEY"):
            base, key = self.env["BACKUP_LUNA_BASE_URL"], self.env["BACKUP_LUNA_API_KEY"]
        else:
            base = self.env.get(p + "BASE_URL") or self.env.get("AZURE_BASE_URL")
            key = self.env.get(p + "API_KEY") or self.env.get("AZURE_API_KEY")
        with self.lock:
            if (base, key, terra) not in self.clients:
                self.clients[(base, key, terra)] = openai.OpenAI(base_url=base, api_key=key, max_retries=0, timeout=180)
            client = self.clients[(base, key, terra)]
        try:  # never temperature or max_tokens (Luna rejects max_tokens)
            r = client.chat.completions.create(model=call["model"], messages=call["messages"],
                                               max_completion_tokens=call["max_tokens"], reasoning_effort=call["effort"],
                                               prompt_cache_key=f"ta-{call['type']}-{call['model']}")
        except openai.APIStatusError as e:
            raise UpstreamError(e.status_code, str(e.message)) from None
        except openai.APIConnectionError as e:  # includes APITimeoutError
            raise UpstreamError(0, type(e).__name__) from None
        u = r.usage
        det, pdet = getattr(u, "completion_tokens_details", None), getattr(u, "prompt_tokens_details", None)
        return {"text": r.choices[0].message.content or "", "prompt": u.prompt_tokens, "completion": u.completion_tokens,
                "cached": getattr(pdet, "cached_tokens", 0) or 0, "reasoning": getattr(det, "reasoning_tokens", 0) or 0}

    def effort_for(self, model, effort):
        """The requested effort, or the next level up this model has not rejected."""
        with self.lock:
            if (model, effort) not in self.rejected:
                return effort
            i = LEVELS.index(effort) + 1 if effort in LEVELS else 0
            return next((e for e in LEVELS[i:] if (model, e) not in self.rejected),
                        "high" if effort == "xhigh" and (model, "high") not in self.rejected else effort)

    def call_upstream(self, call):
        """Backoff on 429/5xx/timeouts; on a 400 naming reasoning_effort, retry once with the next accepted level."""
        model, moved, attempt = call["model"], False, 0
        call["effort"] = self.effort_for(model, call["effort"])
        while True:
            try:
                return self.upstream(call)
            except UpstreamError as e:
                if e.status == 400 and "reasoning_effort" in str(e) and not moved:
                    with self.lock:
                        self.rejected.add((model, call["effort"]))
                    nxt = self.effort_for(model, call["effort"])
                    if nxt != call["effort"]:
                        call["effort"], moved = nxt, True
                        continue
                if (e.status == 0 or e.status >= 500 or (e.status == 429 and not quota_exhausted(e))) and attempt < len(self.waits):
                    wait = self.waits[attempt]
                    if wait > 0 and e.status == 429:
                        m = re.search(r"retry after (\d+)", str(e), re.I)
                        if m:
                            wait = min(35.0, max(float(wait), float(m.group(1))))
                        wait = wait + random.uniform(0.3, 1.8)
                    time.sleep(wait)
                    attempt += 1
                    continue
                raise

    def chat(self, body):
        """POST /v1/chat/completions -> (HTTP status, JSON body). Identical messages share one upstream call."""
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return 400, err("messages is required")
        key = hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
        with self.lock:
            now = time.time()
            for k in [k for k, v in self.recent.items() if v[2] and now - v[2] > DEDUPE_S]:
                del self.recent[k]
                self.cache_meta.pop(k, None)
            while len(self.recent) >= MAX_CACHE:
                oldest = next((k for k, v in self.recent.items() if v[2]), None)
                if oldest is None:
                    break
                del self.recent[oldest]
                self.cache_meta.pop(oldest, None)
            entry, mine = self.recent.get(key), False
            if entry is None:
                entry, mine = [threading.Event(), None, 0.0], True
                self.recent[key] = entry
        if not mine:
            entry[0].wait()
            res = entry[1]
            with self.lock:
                task = dict(self.task or {})
                meta = self.cache_meta.get(key)
            if res and res[0] == 200 and meta and task.get("task_id") and task.get("task_id") != meta["task_id"]:
                row = dict(meta["row"])
                row.update({"ts": round(time.time(), 3), "task_id": task.get("task_id"),
                            "difficulty": task.get("difficulty") or "simple", "goal": self.red(task.get("goal")),
                            "route_reason": row["route_reason"] + " (cached)",
                            "usage": {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0},
                            "cost_usd": 0.0, "latency_ms": 0})
                self.record(row)
                print(f"{self.name} {row['type']} {row['model']} {row['effort']} 0ms $0.00000 (cached)", flush=True)
            return res
        try:
            res = self.answer(msgs, cache_key=key)
        except Exception as e:  # never leave waiters hanging
            res = 500, err(f"proxy error: {type(e).__name__}")
        # A finished PLAN is not reused: the app re-asks an unreadable plan with identical messages and needs a fresh answer.
        is_plan = call_type(next((split_content(m.get("content"))[0] for m in msgs if m.get("role") == "system"), "")) == "PLAN"
        with self.lock:
            entry[1] = res
            if res[0] == 200 and not is_plan:
                entry[2] = time.time()
            else:
                self.recent.pop(key, None)  # failures are not cached: the next retry tries again
                self.cache_meta.pop(key, None)
        entry[0].set()
        return res

    def answer(self, msgs, cache_key=None):
        system = next((split_content(m.get("content"))[0] for m in msgs if m.get("role") == "system"), "")
        parts = [split_content(m.get("content")) for m in msgs if m.get("role") == "user"]
        user, images = "\n".join(t for t, _ in parts), [i for _, im in parts for i in im]
        typ = call_type(system)
        with self.lock:
            task = dict(self.task or {})
        difficulty = task.get("difficulty") or "simple"
        which, effort, reason = route(self.cfg, typ, user, difficulty)
        max_tokens = 6000 if typ == "PLAN" else 3000  # reasoning tokens count against this
        if self.budget.stopped():
            return 503, err("budget reached (data/STOP exists)")
        text_json = json.dumps([{"role": m.get("role"), "content": split_content(m.get("content"))[0]} for m in msgs])
        rid = self.budget.reserve(cost(self.max_price(), len(text_json) / 3.5 + IMAGE_TOKENS * len(images), max_tokens))
        if rid is None:
            return 503, err("budget reached")
        call = {"type": typ, "which": which, "model": self.cfg(MODELS[which]), "effort": effort, "max_tokens": max_tokens,
                "messages": msgs, "reason": reason}
        t0, out, error, usd = time.time(), None, None, 0.0
        try:
            out, _, price = self.call_routed(call)
            usd = cost(price, out["prompt"], out["completion"], out.get("cached", 0))
        except UpstreamError as e:
            error = f"HTTP {e.status}: {e}"[:300]
        except Exception as e:
            error = f"{type(e).__name__}: {e}"[:300]
        finally:
            self.budget.settle(rid, usd)
        ms = int((time.time() - t0) * 1000)
        reply = strip_think(out["text"]) if out else None
        model = call["model"]  # the model that answered (or failed last), after any deployment fallback
        if call["which"] != which:
            reason += f" ({which} down)"
        row = {
            "ts": round(t0, 3), "proxy": self.name, "task_id": task.get("task_id"), "difficulty": difficulty,
            "goal": self.red(task.get("goal")), "type": typ, "model": model, "effort": call["effort"], "route_reason": reason,
            "system": self.red(system), "user": self.red(user), "image": self.save_image(images[0]) if images else None,
            "reply": self.red(reply),
            "usage": {k: out[k] for k in ("prompt", "cached", "completion", "reasoning")} if out else None,
            "cost_usd": round(usd, 8), "latency_ms": ms, "error": self.red(error)}
        if cache_key and not error and typ != "PLAN":
            with self.lock:
                self.cache_meta[cache_key] = {"task_id": task.get("task_id"), "row": row}
        self.record(row)
        print(f"{self.name} {typ} {model} {call['effort']} {ms}ms ${usd:.5f}" + (" ERROR" if error else ""), flush=True)
        if error:
            return 503, err(f"upstream failed: {self.red(error)}")
        # reasoning_tokens is reported as at least 1 on purpose: Api.kt then treats this endpoint as a thinking model
        # and waits 90 s instead of 30 s for a reply (Terra plans can be slow). completion_tokens counts only the
        # visible answer, so the app's "far more tokens than the answer" check sees normal numbers.
        p, c = out["prompt"], max(1, out["completion"] - out["reasoning"])
        return 200, {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(t0), "model": "teacher",
                     "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
                               "completion_tokens_details": {"reasoning_tokens": max(1, out["reasoning"])}}}

    def save_image(self, jpeg):
        rel = f"images/{hashlib.sha1(jpeg).hexdigest()}.jpg"
        if not (self.data / rel).exists():
            (self.data / rel).write_bytes(jpeg)
        return rel

    def record(self, row):
        with self.rec_lock, open(self.data / "calls" / f"{self.name}.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, as the app reuses connections

    def log_message(self, *args):  # quiet: the proxy prints its own one-line summary per call
        pass

    def reply(self, status, obj):
        b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p, path = self.server.proxy, self.path.split("?", 1)[0].rstrip("/")
        if path in ("/v1/models", "/models"):
            return self.reply(200, {"object": "list", "data": [{"id": "teacher", "object": "model"}]})
        self.reply(*((200, p.health()) if path == "/health" else (404, err(f"not found: {path}"))))

    def do_POST(self):
        p, path = self.server.proxy, self.path.split("?", 1)[0].rstrip("/")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self.reply(400, err("body must be a JSON object"))
        routes = {"/v1/chat/completions": lambda: p.chat(body), "/chat/completions": lambda: p.chat(body),
                  "/control/task": lambda: p.set_task(body), "/control/end": lambda: p.set_task(None)}
        self.reply(*routes.get(path, lambda: (404, err(f"not found: {path}")))())


def make_server(proxy, port, host="127.0.0.1"):
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv.proxy = proxy
    return srv


def main():
    ap = argparse.ArgumentParser(description="Recording teacher proxy for one TinyAgent emulator.")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--name", required=True, help="proxy name, used for data/calls/<name>.jsonl")
    ap.add_argument("--host", default="127.0.0.1", help="the emulator reaches the host's 127.0.0.1 as 10.0.2.2")
    ap.add_argument("--mock", action="store_true", help="no network: canned replies, zero cost")
    ap.add_argument("--terra-act", action="store_true", help="route all ACT calls to Terra and use medium effort for PLAN/ACT/LOOK")
    ap.add_argument("--budget", type=float, default=None, help="override BUDGET_USD from .env.local")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.name):
        ap.error("--name may only contain letters, digits, _ and -")
    env = dict(os.environ)
    env.update(load_env(HERE / ".env.local"))
    if a.budget is not None:
        env["BUDGET_USD"] = str(a.budget)
    if a.terra_act:
        env["TERRA_ALL_ACT"] = "1"
        env["TERRA_PLAN_EFFORT"] = env["TERRA_ACT_EFFORT"] = env["TERRA_LOOK_EFFORT"] = "medium"
        env["TERRA_STUCK_EFFORT"] = "xhigh"
    if a.mock:
        env["LUNA_PRICE"] = env["TERRA_PRICE"] = "0,0"
    elif not env.get("AZURE_BASE_URL") or not env.get("AZURE_API_KEY"):
        sys.exit("Set AZURE_BASE_URL and AZURE_API_KEY in .env.local")
    data = Path(env.get("PERF_DATA") or HERE / "data")
    srv = make_server(Proxy(a.name, data, env, upstream=mock_upstream if a.mock else None), a.port, a.host)
    print(f"{a.name}: http://{a.host}:{a.port}/v1 (app Base URL http://10.0.2.2:{a.port}/v1)"
          f"{' [mock]' if a.mock else ''}, data in {data}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
