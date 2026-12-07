"""Text-only inference & evaluation contract for the Zero Performer (0.8B Qwen3.5).

Matches app/src/main/java/app/tinyagent/Llm.kt (PLAN, ACT, CHECK, REPORT) and
stays pure stdlib so it runs unmodified inside both Kaggle SFT and GitHub eval.
"""
import re

CALL_TYPES = ("PLAN", "ACT", "CHECK", "REPORT")
TEXT_CHAT_TYPES = ("TALK", "WRITE")
ALL_SFT_TYPES = CALL_TYPES + TEXT_CHAT_TYPES
MAX_WORDS = {"PLAN": 180, "ACT": 80, "CHECK": 2, "REPORT": 80, "TALK": 160, "WRITE": 260}
_ROBOTIC_RE = re.compile(r"^(?:tap\s+\d+|scroll\s+(?:up|down|left|right)|key\s+(?:back|home|enter|notifications)|y|n|wait|done)$", re.I)
ARROWS = ("=>", "->", "\u2192", "\u21d2")
DIRS = {"down", "up", "left", "right"}
KEYS = {"back", "home", "enter", "notifications"}
ALIASES = {
    "click": "tap",
    "press": "key",
    "swipe": "scroll",
    "launch": "open",
    "input": "type",
    "finished": "done",
    "complete": "done",
    "completed": "done",
    "waiting": "wait",
    "loading": "wait",
}
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text):
    s = THINK_RE.sub("", text or "").split("<think>")[0]
    return s.rsplit("</think>", 1)[-1].strip()


def _clean_line(line):
    s = (line or "").replace("`", "").strip().lstrip("-*\u2022> ")
    i = 0
    while i < len(s) and s[i].isdigit():
        i += 1
    if i > 0 and i < len(s) and s[i] in ".)" and (i + 1 == len(s) or s[i + 1] == " "):
        s = s[i + 1:].strip()
    for p in ("action:", "command:"):
        if s.lower().startswith(p):
            s = s[len(p):].strip()
    if s.lower().startswith("step "):
        t = s[5:].lstrip()
        j = 0
        while j < len(t) and t[j].isdigit():
            j += 1
        if j and len(t) > j and t[j] in ":.)":
            s = t[j + 1:].strip()
    return s.replace("**", "").strip('"\'\u201c\u201d ')


def parse_act(reply):
    """-> (ok, verb, arg) matching Llm.kt / mine_pipeline.parse_cmd."""
    raw = strip_think(reply)
    lines = [_clean_line(ln) for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return False, None, ""
    line = lines[0]
    if "=>" in line:
        return False, None, ""
    low = line.lower()
    words = low.split()
    orig = line.split()
    if not words:
        return False, None, ""
    verb = ALIASES.get(words[0], words[0].rstrip(":"))
    if verb not in {"open", "tap", "type", "scroll", "key", "done", "wait"}:
        return False, None, ""
    rest = " ".join(orig[1:]).strip(": ")
    if verb == "open":
        target = rest.strip().strip('"\'\u201c\u201d`').rstrip(".")
        return (bool(target), "open", target) if target else (False, None, "")
    if verb == "scroll":
        w = rest.strip().strip('"\'\u201c\u201d`()[].,!;').lower()
        return (True, "scroll", w) if w in DIRS else (False, None, "")
    if verb == "key":
        w = rest.strip().strip('"\'\u201c\u201d`()[].,!;').lower()
        return (True, "key", w) if w in KEYS else (False, None, "")
    if verb in ("done", "wait"):
        return True, verb, ""
    if verb == "tap":
        toks = [x for x in rest.split() if x]
        if toks and toks[0].lower() in ("id", "number", "no", "item"):
            toks = toks[1:]
        if toks and toks[0].strip("[]()#.,").isdigit():
            return True, "tap", toks[0].strip("[]()#.,")
        return (bool(rest.strip()), "tap", rest.strip()) if rest.strip() else (False, None, "")
    # type
    toks = rest.split(None, 1)
    if len(toks) == 2 and toks[0].strip("[]()#.,").isdigit():
        return True, "type", f"{toks[0].strip('[]()#.,')} {toks[1]}"
    return (bool(rest.strip()), "type", rest.strip()) if rest.strip() else (False, None, "")


def parse_check(reply):
    """-> (ok, 'Y'|'N'|None)."""
    s = strip_think(reply).strip().strip('"\'`.,!').upper()
    if s in ("Y", "YES", "TRUE"):
        return True, "Y"
    if s in ("N", "NO", "FALSE"):
        return True, "N"
    if s.startswith(("Y ", "YES ")):
        return True, "Y"
    if s.startswith(("N ", "NO ")):
        return True, "N"
    return False, None


def parse_plan(reply):
    """-> (ok, 'answer'|'steps', text_or_list)."""
    s = strip_think(reply)
    lines = [_clean_line(ln) for ln in s.splitlines() if ln.strip()]
    if not lines:
        return False, None, []
    if len(lines) == 1 and lines[0].lower().startswith("answer:"):
        ans = lines[0][7:].strip()
        return (bool(ans), "answer", ans)
    steps = []
    for ln in lines:
        hits = [(ln.find(a), len(a)) for a in ARROWS if ln.find(a) > 0]
        if not hits:
            continue
        pos, alen = min(hits, key=lambda x: x[0])
        left, right = ln[:pos].strip().lstrip("!").strip(), ln[pos + alen:].strip()
        if left and right:
            steps.append((left, right))
    if 1 <= len(steps) <= 10:
        return True, "steps", steps
    return False, None, []


def parse_report(reply):
    s = " ".join(strip_think(reply).split())
    return (bool(s), "text", s)


def parse_talk_or_write(reply):
    """Validate fluent natural language reply (talking, message writing, email drafting) and reject leaked GUI commands."""
    s = strip_think(reply).strip()
    if len(s) < 2 or _ROBOTIC_RE.match(s):
        return False, None, ""
    return True, "text", s


def parse_reply(call_type, reply):
    if call_type == "ACT":
        return parse_act(reply)
    if call_type == "CHECK":
        ok, yn = parse_check(reply)
        return ok, "check", yn
    if call_type == "PLAN":
        return parse_plan(reply)
    if call_type == "REPORT":
        return parse_report(reply)
    if call_type in TEXT_CHAT_TYPES:
        return parse_talk_or_write(reply)
    return False, None, ""


def score_prediction(call_type, gold_reply, pred_reply):
    """-> dict(parse_ok, choice_ok, arg_ok, short_ok) comparing prediction against gold reply."""
    g_ok, g_k, g_v = parse_reply(call_type, gold_reply)
    p_ok, p_k, p_v = parse_reply(call_type, pred_reply)
    short_ok = len(strip_think(pred_reply).split()) <= MAX_WORDS.get(call_type, 80)
    if not p_ok:
        return {"parse_ok": False, "choice_ok": False, "arg_ok": False, "short_ok": short_ok}
    if call_type == "ACT":
        choice_ok = g_ok and (g_k == p_k)
        if g_k == "type" and p_k == "type":
            g_id = (g_v.split(None, 1)[0] if g_v else "")
            p_id = (p_v.split(None, 1)[0] if p_v else "")
            arg_ok = g_id == p_id
        else:
            arg_ok = g_ok and (str(g_v).strip().lower() == str(p_v).strip().lower())
        return {"parse_ok": True, "choice_ok": choice_ok, "arg_ok": choice_ok and arg_ok, "short_ok": short_ok}
    if call_type == "CHECK":
        match = g_ok and (g_v == p_v)
        return {"parse_ok": True, "choice_ok": match, "arg_ok": match, "short_ok": short_ok}
    if call_type == "PLAN":
        choice_ok = g_ok and (g_k == p_k)
        if g_k == "steps" and p_k == "steps":
            n_diff = abs(len(g_v) - len(p_v))
            arg_ok = n_diff <= 1
        else:
            arg_ok = choice_ok
        return {"parse_ok": True, "choice_ok": choice_ok, "arg_ok": choice_ok and arg_ok, "short_ok": short_ok}
    # REPORT
    return {"parse_ok": True, "choice_ok": True, "arg_ok": True, "short_ok": short_ok}


def to_messages(row):
    return [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["user"]},
        {"role": "assistant", "content": (row["reply"] or "").strip()},
    ]
