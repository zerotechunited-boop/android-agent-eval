"""Drives the unchanged TinyAgent app on one emulator over adb:  Driver(serial, proxy_port).setup(); .run_task(task_id, goal)

Screen reading uses tools/Ui.java (app_process + UiAutomation with FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES).
Never use `uiautomator dump` while a task runs: it unbinds TinyAgent's accessibility service, which stops the task
(that was the cause of the early "stopped after 6 s, 1 call" probe runs).
Quick check by hand:  python driver.py --serial emulator-5554 --proxy-port 8081 "open the Clock app"
"""
import argparse, csv, glob, io, json, os, random, re, shutil, subprocess, time, urllib.request
from pathlib import Path

import proxy

HERE = Path(__file__).resolve().parent
SDK = Path(
    os.environ.get("ANDROID_HOME")
    or os.environ.get("ANDROID_SDK_ROOT")
    or (Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk" if os.name == "nt" and os.environ.get("LOCALAPPDATA") else "/usr/local/lib/android/sdk")
)
ADB = str(SDK / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb"))
APK_GLOB = str(HERE.parent / "app" / "build" / "outputs" / "apk" / "debug" / "*.apk")
PKG, SERVICE = "app.tinyagent", "app.tinyagent/app.tinyagent.Phone"
UI = "CLASSPATH=/data/local/tmp/ui.dex app_process /system/bin Ui"
OVERLAY, APP_WIN = 4, 1  # AccessibilityWindowInfo types
KEEP = {PKG, "com.google.android.apps.nexuslauncher", "com.android.systemui", "android"}  # never force-stopped
CHROME = "com.android.chrome"
# Never `pm clear`ed after a task: Google-account core apps, Chrome (gets a blank tab instead), and system parts whose
# windows show up during tasks (permission dialogs, installer, keyboard).
NO_CLEAR = KEEP | {CHROME, "com.google.android.gms", "com.android.vending", "com.google.android.gsf",
                   "com.google.android.permissioncontroller", "com.android.permissioncontroller",
                   "com.google.android.packageinstaller", "com.android.packageinstaller",
                   "com.google.android.inputmethod.latin", "com.android.settings.intelligence"}
CHROME_CLEAR_EVERY = 20  # tasks that touched Chrome between two `pm clear com.android.chrome` (first-run screens then)
CLEAR_SHARE = 0.2  # share of tasks after which the touched apps are `pm clear`ed; after the others they are force-stopped
TASK_TIMEOUT_S, STOP_WAIT_S, POLL_S = 480, 90, 2


class DeviceError(Exception):
    pass


def build_dex():
    """tools/ui.dex from tools/Ui.java (javac + d8), rebuilt when the source is newer."""
    src, dex = HERE / "tools" / "Ui.java", HERE / "tools" / "ui.dex"
    if dex.exists() and dex.stat().st_mtime >= src.stat().st_mtime:
        return dex
    out = HERE / "tools" / "cls"
    out.mkdir(exist_ok=True)
    jar = sorted(glob.glob(str(SDK / "platforms" / "android-*" / "android.jar")))[-1]
    d8 = sorted(glob.glob(str(SDK / "build-tools" / "*" / ("d8.bat" if os.name == "nt" else "d8"))))[-1]
    subprocess.run(["javac", "-nowarn", "-source", "11", "-target", "11", "-cp", jar, "-d", str(out), str(src)], check=True, capture_output=True)
    subprocess.run([d8, "--min-api", "30", "--output", str(out), *map(str, out.glob("*.class"))], check=True, capture_output=True)
    os.replace(out / "classes.dex", dex)
    shutil.rmtree(out, ignore_errors=True)
    return dex


def parse_ui(text):
    """Ui dump output -> [{"type", "pkg", "nodes": [{"cls", "text", "desc", "b": (l, t, r, b), "flags"}]}]."""
    wins = []
    for line in text.splitlines():
        f = line.split("\t")
        if f[0] == "W" and len(f) >= 4:
            wins.append({"type": int(f[1]) if f[1].lstrip("-").isdigit() else 0, "pkg": f[2], "nodes": []})
        elif f[0] == "N" and len(f) >= 6 and wins:
            b = tuple(int(x) for x in f[4].split(",")) if re.fullmatch(r"-?\d+(,-?\d+){3}", f[4]) else (0, 0, 0, 0)
            wins[-1]["nodes"].append({"cls": f[1], "text": f[2], "desc": f[3], "b": b, "flags": f[5] if len(f) > 5 else ""})
    return wins


def parse_runs(text):
    """runs.csv -> list of row dicts (header skipped)."""
    rows = list(csv.DictReader(io.StringIO(text))) if text.startswith("goal,") else []
    return [r for r in rows if r.get("status")]


def screen_text(wins, password=""):
    """Final screen summary: node texts per window, TinyAgent's own windows left out, password values never included."""
    out = []
    for w in wins:
        if w["pkg"] == PKG or w["type"] == OVERLAY:
            continue
        out.append(f"## {w['pkg']}")
        for n in w["nodes"]:
            if "p" in n["flags"]:
                out.append("[password field]")
            elif n["text"] or n["desc"]:
                s = " | ".join(x for x in (n["text"], n["desc"]) if x)
                out.append(s.replace(password, "<password>") if password else s)
    return "\n".join(out) + "\n"


class Driver:
    def __init__(self, serial, proxy_port, log=print, env=None, data=None):
        self.serial, self.port, self.log = serial, proxy_port, log
        self.env = env or {**os.environ, **proxy.load_env(HERE / ".env.local")}
        self.data = Path(data or self.env.get("PERF_DATA") or HERE / "data")
        self.password = self.env.get("GOOGLE_TEST_PASSWORD", "")
        self.chrome_uses = 0

    # ---- adb plumbing
    def adb(self, *args, input=None, timeout=60):
        for attempt in range(3):
            try:
                r = subprocess.run([ADB, "-s", self.serial, *args], input=input, capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:
                self.log(f"{self.serial}: adb {' '.join(args)[:60]} timed out after {timeout} s")
                self.reconnect()
                continue
            err = r.stderr.decode("utf-8", "replace")
            if r.returncode != 0 and re.search(r"offline|not found|no devices|closed|unauthorized|protocol fault", err):
                self.log(f"{self.serial}: adb: {err.strip()[:120]}")
                self.reconnect()
                continue
            return r.stdout.decode("utf-8", "replace")
        raise DeviceError(f"{self.serial} is not responding")

    def sh(self, cmd, **kw):
        return self.adb("shell", cmd, **kw)

    def reconnect(self):
        subprocess.run([ADB, "reconnect", "offline"], capture_output=True, timeout=30)
        try:
            subprocess.run([ADB, "-s", self.serial, "wait-for-device"], capture_output=True, timeout=90)
        except subprocess.TimeoutExpired:
            pass

    def online(self):
        try:
            r = subprocess.run([ADB, "-s", self.serial, "shell", "getprop sys.boot_completed"], capture_output=True, timeout=20)
            return r.stdout.strip() == b"1"
        except subprocess.TimeoutExpired:
            return False

    def ui(self):
        for _ in range(3):
            wins = parse_ui(self.sh(UI + " dump", timeout=20))  # Ui.java itself gives up after 10 s
            if wins:
                return wins
            time.sleep(1)
        return []

    def click(self, pkg, text):
        return self.sh(f"{UI} click {pkg} '{text}'", timeout=30).strip() == "ok"

    def tap(self, b):
        self.sh(f"input tap {(b[0] + b[2]) // 2} {(b[1] + b[3]) // 2}")

    def rows(self):
        return parse_runs(self.sh(f"run-as {PKG} cat files/runs.csv 2>/dev/null"))

    # ---- setup
    def bound(self):
        return "label=TinyAgent" in self.sh("dumpsys accessibility | grep 'Bound services'")

    def ensure_a11y(self):
        if self.bound():
            return
        self.log(f"{self.serial}: accessibility service not bound: toggling it")
        self.sh("settings put secure enabled_accessibility_services null")
        time.sleep(1)
        self.sh(f"settings put secure enabled_accessibility_services {SERVICE}; settings put secure accessibility_enabled 1")
        for _ in range(20):
            time.sleep(1)
            if self.bound():
                return
        raise DeviceError("TinyAgent accessibility service did not bind")

    def prefs_xml(self):
        s = {"url": f"http://10.0.2.2:{self.port}/v1", "model": "teacher"}
        b = {"vis": True, "privacy": True, "askedBattery": True, "risky": False, "every": False}
        lines = [f'    <string name="{k}">{v}</string>' for k, v in s.items()]
        lines += [f'    <boolean name="{k}" value="{str(v).lower()}" />' for k, v in b.items()]
        return "<?xml version='1.0' encoding='utf-8' standalone='yes' ?>\n<map>\n" + "\n".join(lines) + "\n</map>\n"

    def setup(self):
        """Install the APK if missing, write settings, keep the screen on, enable accessibility, open the chat."""
        if not self.online():
            self.reconnect()
            if not self.online():
                raise DeviceError(f"{self.serial} is not booted")
        if PKG not in self.sh(f"pm path {PKG}"):
            apk = max(glob.glob(APK_GLOB), key=os.path.getmtime)
            self.log(f"{self.serial}: installing {Path(apk).name}")
            self.adb("install", "-r", "-g", apk, timeout=300)
        self.adb("push", str(build_dex()), "/data/local/tmp/ui.dex")
        want = self.prefs_xml()
        have = self.sh(f"run-as {PKG} cat shared_prefs/settings.xml 2>/dev/null")
        if any(l.strip() not in have for l in want.splitlines()[2:-1]):  # the running app caches prefs: restart it once
            self.log(f"{self.serial}: writing TinyAgent settings")
            tmp = self.data / f"settings_{self.serial}.xml"
            tmp.write_text(want, "utf-8")
            self.sh(f"am force-stop {PKG}")  # setup only: unbinds the service, re-enabled below
            self.adb("push", str(tmp), "/data/local/tmp/ta_settings.xml")
            self.sh(f"run-as {PKG} sh -c 'mkdir -p shared_prefs && cp /data/local/tmp/ta_settings.xml shared_prefs/settings.xml'; "
                    "rm /data/local/tmp/ta_settings.xml")
            tmp.unlink()
        self.sh("settings put global window_animation_scale 0; settings put global transition_animation_scale 0; "
                "settings put global animator_duration_scale 0; settings put system screen_off_timeout 1800000; "
                f"svc power stayon true; dumpsys deviceidle whitelist +{PKG} >/dev/null; input keyevent 224; wm dismiss-keyguard")
        self.ensure_a11y()
        self.open_chat()

    # ---- the chat screen
    def chat_nodes(self, wins):
        return [n for w in wins if w["pkg"] == PKG and w["type"] == APP_WIN for n in w["nodes"]]

    def open_chat(self):
        """Bring the chat to the front and dismiss startup dialogs -> its nodes."""
        for _ in range(5):
            self.sh(f"am start -n {PKG}/.Main >/dev/null")
            time.sleep(1.5)
            nodes = self.chat_nodes(self.ui())
            texts = {n["text"] for n in nodes}
            for b in ("I understand", "Later"):
                if b in texts:
                    self.click(PKG, b)
                    time.sleep(1)
            if {"I understand", "Later"} & texts:
                continue
            if any(n["cls"].endswith("EditText") for n in nodes) and ({"Send", "Stop"} & texts):
                return nodes
            self.sh("input keyevent 4")  # something else is in front (a system dialog)
        raise DeviceError("could not open the TinyAgent chat")

    def ready(self):
        if not self.online():
            self.reconnect()
            if not self.online():
                raise DeviceError(f"{self.serial} is offline")
        self.sh("input keyevent 224; wm dismiss-keyguard")
        self.ensure_a11y()

    def reset(self):
        """Home screen, close the apps earlier tasks opened (never TinyAgent), undo settings that break later tasks."""
        used = set(re.findall(r"A=\d+:([\w.]+)", self.sh("dumpsys activity recents"))) - KEEP
        self.sh("input keyevent 3; cmd statusbar collapse; " + "".join(f"am force-stop {p}; " for p in sorted(used)) +
                "cmd connectivity airplane-mode disable; svc wifi enable; svc data enable; "
                "[ \"$(settings get system font_scale)\" = 1.0 ] || settings put system font_scale 1.0; "
                "wm density | grep -q Override && wm density reset; true")
        return used

    def installed(self):
        """-> (launcher packages, all packages) installed on the emulator."""
        launch = re.findall(r"^\s*([\w.]+)/", self.sh("cmd package query-activities --brief -a android.intent.action.MAIN "
                                                     "-c android.intent.category.LAUNCHER"), re.M)
        return sorted(set(launch)), set(re.findall(r"^package:([\w.]+)", self.sh("pm list packages"), re.M))

    def chrome_blank(self):
        """Chrome with one blank tab: open about:blank, close every other tab over Chrome's DevTools socket."""
        self.sh(f"am start -a android.intent.action.VIEW -d about:blank {CHROME} >/dev/null")
        time.sleep(2)
        port = self.adb("forward", "tcp:0", "localabstract:chrome_devtools_remote").strip()
        closed = 0
        try:
            if port.isdigit():
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=10) as r:
                    tabs = json.loads(r.read())
                for t in tabs:
                    if t.get("type") == "page" and t.get("url") != "about:blank":
                        urllib.request.urlopen(f"http://127.0.0.1:{port}/json/close/{t['id']}", timeout=10).read()
                        closed += 1
        except (OSError, ValueError) as x:
            self.log(f"{self.serial}: chrome tabs not closed: {x}")
        finally:
            if port.isdigit():
                self.adb("forward", "--remove", f"tcp:{port}")
        return closed

    def clean_after(self, touched, task_id=""):
        """After a task: the apps it touched (except NO_CLEAR) are `pm clear`ed after CLEAR_SHARE of the tasks (random,
        seeded by the task id) and otherwise force-stopped, so they reopen at their start screen without first-run
        screens and sign-in walls every time. Chrome goes back to one blank tab (cleared every CHROME_CLEAR_EVERY Chrome
        tasks), then the home screen. -> list of what was done."""
        touched = {p for p in touched if re.fullmatch(r"[\w.]+", p or "")}  # windows without a package report ""
        clear = random.Random(f"clear-{task_id}").random() < CLEAR_SHARE
        done = [f"{'clear' if clear else 'stop'} {p}" for p in sorted(touched - NO_CLEAR)]
        for p in sorted(touched - NO_CLEAR):
            self.sh(f"pm clear {p} >/dev/null" if clear else f"am force-stop {p}")
        if CHROME in touched:
            self.chrome_uses += 1
            if self.chrome_uses % CHROME_CLEAR_EVERY == 0:
                self.sh(f"pm clear {CHROME} >/dev/null")
                done.append(f"clear {CHROME}")
            else:
                done.append(f"chrome blank tab ({self.chrome_blank()} closed)")
                self.sh(f"am force-stop {CHROME}")
        self.sh("input keyevent 3")
        return done

    def pill(self, wins=None):
        """The ask pill's question ('' if it has no text) or None when no question is shown."""
        for w in wins if wins is not None else self.ui():
            if w["type"] == OVERLAY and w["pkg"] == PKG:
                texts = [n["text"] for n in w["nodes"] if n["text"]]
                if "Continue" in texts:
                    return next((t for t in texts if t not in ("Continue", "Stop", "Close")), "")
        return None

    def answer(self, question):
        """Password prompt: type the test password into the password field, then Continue. Anything else: Stop."""
        if "password" in question.lower() and self.password:
            field = next((n for w in self.ui() if w["pkg"] != PKG and w["type"] != OVERLAY for n in w["nodes"]
                          if "p" in n["flags"] and "e" in n["flags"]), None)
            if field:
                self.tap(field["b"])
                time.sleep(1)
                ok = self.sh(f"{UI} settext password", input=self.password.encode()).strip() == "ok"
                self.log(f"{self.serial}: password prompt: {'typed the test password' if ok else 'could not type it'}")
                if ok:
                    self.click("overlay", "Continue")
                    return "password"
        self.log(f"{self.serial}: ask '{question[:60]}': Stop")
        self.click("overlay", "Stop")
        return "stop"

    def run_task(self, task_id, goal):
        """Types the goal into the chat and waits for its runs.csv row.
        -> {"status", "seconds", "wall_s", "row", "asks", "used_apps"}; status is the harness status or a driver error."""
        self.ready()
        used = self.reset()
        nodes = self.open_chat()
        if "Stop" in {n["text"] for n in nodes}:  # a task is still running (should not happen): stop it
            self.click(PKG, "Stop")
            time.sleep(5)
        self.click(PKG, "New chat")
        n0, asks = len(self.rows()), []
        for _ in range(3):
            self.sh(f"{UI} settext {PKG}", input=goal.encode("utf-8"))
            edit = next((n for n in self.chat_nodes(self.ui()) if n["cls"].endswith("EditText")), None)
            if edit and "h" not in edit["flags"] and edit["text"] == goal:
                break
            time.sleep(1)
        else:
            return {"status": "driver: goal not typed", "seconds": 0, "wall_s": 0, "row": None, "asks": [], "used_apps": sorted(used),
                    "touched": []}
        self.click(PKG, "Send")
        t0, stop_at, status, row, checked, touched = time.time(), None, None, None, time.time(), set()
        while True:
            time.sleep(POLL_S)
            rows = self.rows()
            if len(rows) > n0:
                row = rows[-1]
                status = row["status"]
                if row["goal"] != goal:
                    self.log(f"{self.serial}: warning: runs.csv goal differs from the typed goal")
                break
            el = time.time() - t0
            if stop_at is None and el > TASK_TIMEOUT_S:
                self.log(f"{self.serial}: {task_id} timed out after {int(el)} s: Stop")
                self.sh("input keyevent 25")  # TinyAgent's volume-down kill switch
                self.click("overlay", "Stop")
                stop_at = time.time()
            if stop_at and time.time() - stop_at > STOP_WAIT_S:
                status = "driver: no runs.csv row"
                break
            wins = self.ui()
            touched |= {w["pkg"] for w in wins if w["type"] == APP_WIN and w["pkg"] != PKG}
            q = self.pill(wins)
            if q is not None:
                asks.append(self.answer(q))
                time.sleep(2)
            if time.time() - checked > 30:
                checked = time.time()
                if not self.bound():
                    status = "driver: accessibility unbound"
                    self.ensure_a11y()
                    break
        time.sleep(1.5)
        wall = round(time.time() - t0, 1)
        try:
            final = self.ui()
            touched |= {w["pkg"] for w in final if w["type"] == APP_WIN and w["pkg"] != PKG}
            (self.data / "final").mkdir(parents=True, exist_ok=True)
            (self.data / "final" / f"{task_id}.txt").write_text(screen_text(final, self.password), "utf-8")
        except DeviceError:
            pass
        return {"status": status, "seconds": int(row["seconds"]) if row else int(wall), "wall_s": wall, "row": row,
                "asks": asks, "used_apps": sorted(used), "touched": sorted(touched)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run one goal on one emulator (the proxy must be running).")
    ap.add_argument("--serial", default="emulator-5554")
    ap.add_argument("--proxy-port", type=int, default=8081)
    ap.add_argument("goal")
    a = ap.parse_args()
    d = Driver(a.serial, a.proxy_port)
    d.setup()
    print(d.run_task(f"manual-{int(time.time())}", a.goal))
