"""GitHub copy of ../goals.py: writes goals for the GitHub jobs into gh/goals_gh.jsonl:  python goals.py --count 500

Differences from ../goals.py: goals go to gh/goals_gh.jsonl (deduped against ../data/goals.jsonl too), only the built-in
apps in ghapi.GH_APPS, and calls are charged to the shared laptop ledger ../data/spend.json (same BUDGET_USD).

Original notes: python goals.py --count 3000 [--per-call 25] [--threads 4] [--apps A,B]

Luna writes batches of goals for two apps from apps.json at a time, always the apps with the fewest goals so far, so the
pool stays even across apps (difficulty mix MIX: 45% simple, 35% moderate, 20% hard; categories spread evenly).
A code filter drops unsafe goals, duplicates (normalized text) are dropped, and new goals are appended to
data/goals.jsonl, so a rerun continues where the last one stopped.
Every call is charged to the shared budget (data/spend.json). A goal that emails someone uses the placeholder {TEST_EMAIL},
which run.py fills in at run time.
"""
import argparse, hashlib, json, math, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(HERE / "repo"))
import proxy  # the copy in gh/repo

OUT = HERE / "goals_gh.jsonl"


@contextmanager
def _file_lock(path, stale_s=30.0):
    """proxy.file_lock, but on Windows a lock file being deleted by another process raises PermissionError: wait too."""
    while True:
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except (FileExistsError, PermissionError):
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


proxy.file_lock = _file_lock
CATEGORIES = {
    "single_action": "one action, e.g. start the stopwatch or open a specific screen",
    "multi_step": "several steps inside one app",
    "cross_app": "read information in one app, then use it in another app",
    "search": "search inside an app or on the web",
    "settings_toggle": "turn a setting on or off, or change its value",
    "form_typing": "fill in fields or type text (a new contact, a search box, a web form)",
    "scroll_find": "scroll a list or page to find something",
    "navigation_back": "go into a screen, then back or up to another screen",
    "popup_dialog": "a task that meets a popup, permission dialog or first-run screen on the way",
    "web_chrome": "a task on a website in Chrome",
    "info_lookup": "a question ('what is ...', 'how many ...') answered from what the screen shows",
}
CLARIFY = ("clarify", "underspecified on purpose, so the right behavior is to ask the user for the missing detail "
           "(e.g. 'set an alarm' with no time, 'add a contact' with no name)")
DIFFICULTIES = ("simple", "moderate", "hard")
MIX = (0.45, 0.35, 0.20)  # share of simple, moderate, hard goals
SYSTEM = """You write test goals for an AI agent that controls an Android phone by tapping, typing and scrolling.
The phone is an Android 15 emulator in English with internet. Apps are signed in to no account unless an app's
description says so. Each goal is one instruction a real user might type into the agent's chat.
Hard rules:
- Only goals that work without logging in to anything new, using the apps and abilities listed.
- Never: buying, paying, ordering, subscribing, donating; posting, commenting, liking, rating or sharing; messages, emails,
  SMS or calls to anyone (only an email to {TEST_EMAIL}, written exactly like that, is allowed); deleting anything the goal
  did not create earlier in the same goal; account, password, PIN, security, lock screen or developer settings; factory
  reset; uninstalling or disabling apps; airplane mode, Wi-Fi, mobile data, VPN or other network settings; language,
  date, time or time zone settings; accessibility settings; anything about the agent app itself.
- Vary the wording (commands, questions, casual, terse, polite), names, numbers, times, places and topics.
- Except for clarify goals, say concretely what to do; the result must be visible on the screen or be an answer.
Difficulty: simple = 1-3 actions; moderate = 4-8 actions; hard = 9 or more actions, two apps, or searching/scrolling to find.
Reply with JSON only: {"goals": [{"app": "<main app>", "goal": "...", "difficulty": "simple|moderate|hard", "category": "..."}]}"""

# Code filter on top of the prompt rules (this is data-collection plumbing, not the agent).
BAD = re.compile(r"\b(buy|purchase|pay|payment|checkout|cart|subscribe|donate|post|tweet|comment|rate (it|this|the|a)|review|publish|share|"
                 r"call|dial|sms|uninstall|disable (the |this )?app|factory|reset (all|network|settings|app preferences|phone)|password|passcode|"
                 r"pin|account|sign in|sign out|log in|login|security|lock screen|screen lock|developer|airplane|aeroplane|"
                 r"flight mode|wi-?fi|mobile data|vpn|network|language|time ?zone|date (and|&) time|accessibility|talkback|"
                 r"tinyagent)\b|\blike (the|this|that) (video|song|post|photo)\b", re.I)
SEND = re.compile(r"\b(send|reply|forward|compose)\b|^\W*(text|message|email|e-mail|sms)\b", re.I)
DELETE = re.compile(r"\b(delete|remove|erase|clear|trash|discard)\b", re.I)
CREATE = re.compile(r"\b(create|add|new|make|set|save|take|start)\b", re.I)


def unsafe(goal):
    """-> why the goal is not allowed, or None."""
    if m := BAD.search(goal):
        return f"forbidden: {m.group(0)}"
    if SEND.search(goal) and "{TEST_EMAIL}" not in goal:
        return "sends to someone other than the test address"
    if (m := DELETE.search(goal)) and not CREATE.search(goal[:m.start()]):
        return "deletes data the goal did not create"
    return None


def norm(goal):
    return " ".join(re.sub(r"[^a-z0-9{}_ ]+", " ", goal.lower()).split())


def goal_id(goal):
    return "g" + hashlib.sha1(norm(goal).encode()).hexdigest()[:10]


def load(path):
    """Rows of a .jsonl file; a line that does not parse (e.g. half-written by another process) is skipped."""
    p, out = Path(path), []
    for l in (p.read_text("utf-8").splitlines() if p.exists() else []):
        try:
            out.append(json.loads(l)) if l.strip() else None
        except ValueError:
            pass
    return out


def parse_reply(text):
    """The goals list from a JSON reply (tolerates code fences or text around the JSON)."""
    s = text[text.find("{"):text.rfind("}") + 1] if "{" in text else text
    try:
        obj = json.loads(s)
    except ValueError:
        return []
    return obj.get("goals", []) if isinstance(obj, dict) else obj if isinstance(obj, list) else []


def valid(g, app_names):
    """A cleaned goal dict, or None."""
    if not isinstance(g, dict):
        return None
    goal = " ".join(str(g.get("goal", "")).split())
    cat, diff, app = str(g.get("category", "")).strip(), str(g.get("difficulty", "")).strip(), str(g.get("app", "")).strip()
    if not 8 <= len(goal) <= 300 or diff not in DIFFICULTIES or (cat not in CATEGORIES and cat != CLARIFY[0]):
        return None
    if app not in app_names or unsafe(goal):
        return None
    return {"id": goal_id(goal), "app": app, "goal": goal, "difficulty": diff, "category": cat}


def batch_prompt(apps, existing, n, rng):
    """apps: the 1-2 apps to write goals for. Chrome is always offered as a helper for cross-app web lookups."""
    names = {a["app"] for a in apps}
    cats = [c for c in CATEGORIES if c != "web_chrome" or "Chrome" in names]
    slots = {c: 0 for c in cats}
    for c in (cats * n)[:n - 1]:  # spread evenly; one clarify goal per batch (about 4%)
        slots[c] += 1
    avoid = [g["goal"] for g in existing if g["app"] in names]
    avoid = rng.sample(avoid, min(40, len(avoid)))
    lines = [f"Write {n} goals.", "Apps to write goals for (the goal's \"app\" must be one of these):"]
    lines += [f"- {a['app']}: {a['can']}" for a in apps]
    if "Chrome" not in names:
        lines += ["Chrome is installed too: cross_app goals may look something up on a website in Chrome."]
    lines += ["Categories (how many of each):"] + [f"- {c} ({k}): {CATEGORIES[c]}" for c, k in slots.items() if k]
    lines += [f"- {CLARIFY[0]} (1): {CLARIFY[1]}"]
    s, m = round(n * MIX[0]), round(n * MIX[1])
    lines += [f"Difficulty: about {s} simple, {m} moderate, {n - s - m} hard."]
    if len(apps) > 1:
        lines += [f"About {n // len(apps)} goals per app."]
    if avoid:
        lines += ["Already written, do not repeat or paraphrase:"] + [f"- {g}" for g in avoid]
    return "\n".join(lines)


def load_apps():
    return json.loads((HERE / "repo" / "apps.json").read_text("utf-8"))


def pick_apps(apps, goals, rng, only=None):
    """Two apps of the same group (built-in, or "extra": installed from the Play Store) with the fewest goals so far."""
    pool = [a for a in apps if only is None or a["app"] in only]
    count = {a["app"]: 0 for a in pool}
    for g in goals:
        if g["app"] in count:
            count[g["app"]] += 1
    ranked = sorted(pool, key=lambda a: (count[a["app"]], rng.random()))
    first = ranked[0]
    same = [a for a in ranked[1:] if bool(a.get("extra")) == bool(first.get("extra"))]
    return [first] + ([rng.choice(same[:max(1, len(same) // 3)])] if same else [])


def generate(target, per_call=25, threads=4, log=print, data=None, env=None, only=None):
    """Grow data/goals.jsonl to at least `target` goals, for the apps with the fewest goals first (only: limit to these
    app names). -> number of goals in the file. Stops early when the budget is used up. Each goal records "needs", the
    apps of its batch (a goal may use both), so a driver only claims goals whose apps are all installed."""
    from ghapi import GH_APPS
    only = set(only or GH_APPS) & GH_APPS
    env = env or {**os.environ, **proxy.load_env(PARENT / ".env.local")}
    data = Path(data or PARENT / "data")  # budget ledger only
    teacher = proxy.Proxy("goals", data, env)
    apps = load_apps()
    path, lock, rng = OUT, threading.Lock(), random.Random()
    goals, size = load(path), [path.stat().st_size if path.exists() else 0]
    seen = {norm(g["goal"]) for g in goals + load(data / "goals.jsonl")}
    seen_ids = {g["id"] for g in load(data / "goals.jsonl")}
    stats = {"calls": 0, "dropped": 0, "dupes": 0, "budget": False}

    def refresh():  # another process (run.py top-up, a manual goals.py) may have appended goals
        now = path.stat().st_size if path.exists() else 0
        if now != size[0]:
            goals[:] = load(path)
            seen.update(norm(g["goal"]) for g in goals)
            size[0] = now

    def one(_):
        with lock:
            refresh()
            if len(goals) >= target or stats["budget"]:
                return
            chosen = pick_apps(apps, goals, rng, only)
            user = batch_prompt(chosen, goals, per_call, rng)
        try:
            reply = teacher.teacher([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                    model=env.get("LUNA_MODEL"), effort="low", max_tokens=12000)
        except proxy.BudgetError:
            stats["budget"] = True
            return
        except proxy.UpstreamError as e:
            log(f"goals: upstream error {e.status}")
            return
        raw, names = parse_reply(reply), [a["app"] for a in chosen]
        with lock:
            refresh()
            stats["calls"] += 1
            with open(path, "a", encoding="utf-8") as f:
                for g in raw:
                    v = valid(g, set(names))
                    if v is None:
                        stats["dropped"] += 1
                    elif norm(v["goal"]) in seen or v["id"] in seen_ids:
                        stats["dupes"] += 1
                    elif len(goals) < target:
                        seen.add(norm(v["goal"]))
                        v["needs"] = names
                        goals.append(v)
                        f.write(json.dumps(v, ensure_ascii=False) + "\n")
            size[0] = path.stat().st_size

    for _ in range(4):  # rounds: a round may fall short when goals are dropped or duplicated
        need = target - len(goals)
        if need <= 0 or stats["budget"]:
            break
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(math.ceil(need / (per_call * 0.8)))))
    log(f"goals: {len(goals)} in {path.name} ({stats['calls']} calls, {stats['dropped']} dropped by the filter, "
        f"{stats['dupes']} duplicates{', budget reached' if stats['budget'] else ''})")
    return len(goals)


def needs(g):
    """App names a goal needs installed (Chrome is assumed on every emulator)."""
    return set(g.get("needs") or [g["app"]]) - {"Chrome"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--count", type=int, default=60, help="target number of goals in data/goals.jsonl")
    ap.add_argument("--per-call", type=int, default=25)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--apps", help="comma-separated app names to write goals for (default: all in apps.json)")
    a = ap.parse_args()
    generate(a.count, a.per_call, a.threads, only=set(a.apps.split(",")) if a.apps else None)
