"""One collection job on a GitHub Actions runner (one emulator):  python job.py   (settings from env, see collect.yml)

Writes .env.local from the job's environment (secrets), starts proxy.py on 127.0.0.1:8081 (the emulator reaches it as
10.0.2.2:8081), sets the emulator up with driver.py, then runs goals from this job's shard of goals.jsonl until the time
is up (MINUTES), the job budget (JOB_BUDGET, its own proxy ledger) is used up, or a stop is requested (HF file STOP or
repo variable COLLECT_STOP). Data goes to data/ and is uploaded to the private HF dataset every UPLOAD_EVERY tasks and at
the end:  <HF_USERNAME>/zero-performer-raw/gh/<RUN_ID>/<JOB>/.   python job.py --upload-only  just uploads.
Console output: task id, status, seconds and cost per task, plus start and stop lines. Nothing from the screen.
"""
import argparse, contextlib, json, os, random, re, shutil, subprocess, sys, time, traceback, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PORT, SERIAL = 8081, "emulator-5554"
ENV_KEYS = ["AZURE_BASE_URL", "AZURE_API_KEY", "LUNA_BASE_URL", "LUNA_API_KEY", "LUNA_MODEL", "TERRA_MODEL", "LUNA_PRICE",
            "TERRA_PRICE", "LUNA_PLAN_EFFORT", "LUNA_ACT_EFFORT", "TERRA_PLAN_EFFORT", "TERRA_ACT_EFFORT", "TERRA_LOOK_EFFORT"]
TASK_MAX_S = 600  # a task never takes longer (driver timeout 480 s + stop wait 90 s + cleanup): no new task this close to the end
UPLOAD_EVERY = 15
BUDGET_MARGIN = 0.08  # USD left in the job budget below which no new task starts (a hard task can cost this much)
PATTERNS = ["calls/*", "results.jsonl", "final/*", "images/*", "spend.json", "status.json", "emu.json", "logs/*"]


def say(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


class Job:
    def __init__(self, a):
        self.a, self.t0 = a, time.time()
        self.name = f"gh-{a.run_id}-{a.job}"
        self.repo = f"{os.environ['HF_USERNAME']}/zero-performer-raw"
        from huggingface_hub import HfApi
        self.hf = HfApi(token=os.environ["HF_TOKEN"])
        self.done, self.since_upload, self.reason, self.var_warned = 0, 0, "", False
        self.counts = {}

    # ---- upload and stop checks
    def status(self):
        import proxy
        b = proxy.Budget(DATA, self.a.budget)
        s = {"run_id": self.a.run_id, "job": self.a.job, "jobs": self.a.jobs, "tasks": self.done, "by_status": self.counts,
             "spent_usd": round(b.spent(), 5) if DATA.exists() else 0, "budget_usd": self.a.budget,
             "minutes_running": round((time.time() - self.t0) / 60, 1), "stop_reason": self.reason,
             "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "status.json").write_text(json.dumps(s, indent=1), "utf-8")
        return s

    def upload(self):
        if not DATA.exists():
            return False
        s = self.status()
        for attempt in range(6):  # 20 jobs share one HF repo: back off on rate limits
            try:
                self.hf.create_repo(self.repo, repo_type="dataset", private=True, exist_ok=True)
                self.hf.upload_folder(repo_id=self.repo, repo_type="dataset", folder_path=str(DATA),
                                      path_in_repo=f"gh/{self.a.run_id}/{self.a.job}", allow_patterns=PATTERNS,
                                      commit_message=f"gh {self.a.run_id}/{self.a.job}: {s['tasks']} tasks")
                say(f"uploaded: {s['tasks']} tasks, ${s['spent_usd']}")
                self.since_upload = 0
                return True
            except Exception as x:
                say(f"upload failed ({type(x).__name__}), retry {attempt + 1}")
                time.sleep(30 * (attempt + 1) + random.random() * 30)
        return False

    def stop_requested(self):
        """'' or why to stop: HF dataset file STOP, or repo variable COLLECT_STOP set to anything but 0/false/no."""
        try:
            if self.hf.file_exists(self.repo, "STOP", repo_type="dataset"):
                return "HF STOP file"
        except Exception:
            pass
        tok, repo = os.environ.get("GH_API_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
        if tok and repo:
            req = urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/variables/COLLECT_STOP",
                                         headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"})
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    v = str(json.loads(r.read()).get("value", "")).strip().lower()
                    if v not in ("", "0", "false", "no"):
                        return "COLLECT_STOP"
            except urllib.error.HTTPError as e:
                if e.code != 404 and not self.var_warned:
                    self.var_warned = True
                    say(f"kill switch: repo variable not readable (HTTP {e.code}); using the HF STOP file only")
            except OSError:
                pass
        return ""

    # ---- proxy
    def health(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def ensure_proxy(self):
        if self.health():
            return
        say("starting proxy")
        out = open(DATA / "logs" / "proxy.log", "a", encoding="utf-8")
        self.proxy = subprocess.Popen([sys.executable, str(HERE / "proxy.py"), "--port", str(PORT), "--name", self.name],
                                      stdout=out, stderr=subprocess.STDOUT, cwd=HERE)
        for _ in range(40):
            time.sleep(0.5)
            if self.health():
                return
        raise RuntimeError("proxy did not start")

    def control(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()

    # ---- emulator
    def setup(self):
        import driver
        self.drv.setup()
        launch, pkgs = self.drv.installed()
        apps = json.loads((HERE / "apps.json").read_text("utf-8"))
        self.apps = {a["app"] for a in apps if a.get("pkg") in pkgs}
        (DATA / "emu.json").write_text(json.dumps({"apps": sorted(self.apps), "launcher_packages": launch}, indent=1), "utf-8")
        say(f"apps installed: {', '.join(sorted(self.apps))}")

    def shard(self, job=None, quiet=False):
        """Goals of one job's shard (default: this job's) that use installed apps, in that job's run order."""
        job = self.a.job if job is None else job
        goals = [json.loads(l) for l in (HERE / "goals.jsonl").read_text("utf-8").splitlines() if l.strip()]
        mine = [g for i, g in enumerate(goals) if i % self.a.jobs == job]
        ok = [g for g in mine if (set(g.get("needs") or []) | {g["app"]}) <= self.apps and "{TEST_EMAIL}" not in g["goal"]]
        random.Random(f"gh-{self.a.run_id}-{job}").shuffle(ok)
        if not quiet:
            say(f"goals: {len(ok)} of {len(mine)} in this shard use installed apps")
        return ok

    def spare(self):
        """After this job's shard: goals of the other shards (next job first), each from the END of its owner's run
        order, so a job that runs out early helps the others without repeating what they run now (they start at the front)."""
        for k in range(1, self.a.jobs):
            yield from reversed(self.shard((self.a.job + k) % self.a.jobs, quiet=True))

    def goals(self):
        """This job's shard, then spare goals; a goal id runs at most once per job."""
        seen = set()
        for g in self.shard():
            seen.add(g["id"])
            yield g
        say("shard used up: taking spare goals from other shards")
        for g in self.spare():
            if g["id"] not in seen:
                seen.add(g["id"])
                yield g

    def run_one(self, g):
        import driver
        task_id = f"{g['id']}-{self.name}-{int(time.time())}"
        self.control("/control/task", {"task_id": task_id, "goal": g["goal"], "difficulty": g["difficulty"]})
        res = {"status": "driver: error", "seconds": 0, "wall_s": 0, "asks": []}
        try:
            res = self.drv.run_task(task_id, g["goal"])
        except driver.DeviceError:
            res["status"] = "driver: device error"
            raise
        finally:
            try:
                self.control("/control/end", {})
            except OSError:
                pass
            p = DATA / "calls" / f"{self.name}.jsonl"
            rows = []
            for l in (p.read_text("utf-8").splitlines() if p.exists() else []):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("task_id") == task_id:
                    rows.append(r)
            row = {"task_id": task_id, "goal_id": g["id"], "emu": self.name, "app": g["app"], "category": g["category"],
                   "difficulty": g["difficulty"], "goal": g["goal"], "status": res["status"], "seconds": res["seconds"],
                   "wall_s": res["wall_s"], "calls": len(rows), "acts": sum(r["type"] == "ACT" for r in rows),
                   "errors": sum(bool(r.get("error")) for r in rows), "usd": round(sum(r.get("cost_usd") or 0 for r in rows), 5),
                   "asks": res["asks"], "touched": res.get("touched", []), "ts": round(time.time(), 1),
                   "source": "gh", "run_id": self.a.run_id, "job": self.a.job}
            with open(DATA / "results.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.done += 1
            self.since_upload += 1
            st = re.sub(r"[^\w :.-]", "", res["status"])[:40]
            self.counts[st] = self.counts.get(st, 0) + 1
            say(f"{task_id} {st} {res['seconds']}s {row['acts']} ACT ${row['usd']}")
        self.drv.clean_after(res.get("touched") or [])
        return row

    def recover(self):
        """The emulator went offline: restart adb, then the emulator itself (AVD 'test' made by android-emulator-runner).
        -> True when it is back."""
        import driver
        say("emulator offline: restarting adb")
        for cmd in (["kill-server"], ["start-server"]):
            subprocess.run([driver.ADB, *cmd], capture_output=True, timeout=60)
        time.sleep(15)
        if self.drv.online():
            return True
        say("restarting the emulator")
        with contextlib.suppress(Exception):
            subprocess.run([driver.ADB, "-s", SERIAL, "emu", "kill"], capture_output=True, timeout=30)
        time.sleep(10)
        subprocess.run(["pkill", "-9", "-f", "qemu-system"], capture_output=True)
        sdk = Path(os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or "/usr/local/lib/android/sdk")
        out = open(DATA / "logs" / "emulator_restart.log", "a")
        subprocess.Popen([str(sdk / "emulator" / "emulator"), "-avd", "test", "-port", "5554", "-no-window", "-gpu",
                          "swiftshader_indirect", "-no-snapshot", "-noaudio", "-no-boot-anim", "-camera-back", "emulated",
                          "-camera-front", "emulated", "-memory", "3072", "-cores", "3"],
                         stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 600:
            time.sleep(15)
            if self.drv.online():
                time.sleep(30)
                self.drv.sh("settings put global window_animation_scale 0; settings put global transition_animation_scale 0; "
                            "settings put global animator_duration_scale 0")
                say(f"emulator back after {int(time.time() - t0)} s")
                return True
        return False

    def main(self):
        import driver, proxy
        say(f"job {self.a.job}/{self.a.jobs} run {self.a.run_id}: {self.a.minutes} min, budget ${self.a.budget}")
        deadline = self.t0 + self.a.minutes * 60
        budget = proxy.Budget(DATA, self.a.budget)
        self.ensure_proxy()
        dlog = open(DATA / "logs" / "driver.log", "a", encoding="utf-8")
        class GhDriver(driver.Driver):
            """The app reaches the proxy over `adb reverse` at 127.0.0.1 instead of 10.0.2.2: on some runners the
            emulator could not connect to 10.0.2.2 at all (every call failed, tasks ended "stopped")."""
            def prefs_xml(self):
                return super().prefs_xml().replace("10.0.2.2", "127.0.0.1")

            def reverse(self):
                if f"tcp:{PORT}" not in self.adb("reverse", "--list"):
                    self.adb("reverse", f"tcp:{PORT}", f"tcp:{PORT}")

            def setup(self):
                self.reverse()
                super().setup()

            def ready(self):
                super().ready()
                self.reverse()

        self.drv = GhDriver(SERIAL, PORT, log=lambda m: (dlog.write(time.strftime("%H:%M:%S ") + m + "\n"), dlog.flush()),
                            env=dict(os.environ), data=DATA)
        for attempt in range(8):  # right after boot the system UI can still be settling (seen: "could not open the chat")
            try:
                self.setup()
                break
            except Exception:
                dlog.write(traceback.format_exc())
                say(f"setup failed, attempt {attempt + 1}")
                time.sleep(45)
                with contextlib.suppress(Exception):
                    self.drv.sh("input keyevent 4; input keyevent 3")
        else:
            self.reason = "emulator setup failed"
            return
        goals, fails, idle, recovered = self.goals(), 0, 0, 0
        for g in goals:
            if time.time() + TASK_MAX_S > deadline:
                self.reason = "time is up"
                break
            if budget.stopped() or budget.spent() > self.a.budget - BUDGET_MARGIN:
                self.reason = "job budget reached"
                break
            why = self.stop_requested()
            if why:
                self.reason = f"stop requested ({why})"
                break
            try:
                self.ensure_proxy()
                row = self.run_one(g)
                fails = 0
                # A task that ends without any model call (seen: the app could not reach the proxy) wastes a goal:
                # set up again after 3 in a row, give up after 6.
                idle = idle + 1 if row["calls"] == 0 else 0
                if idle >= 6:
                    self.reason = "tasks end without model calls"
                    break
                if idle == 3:
                    say("3 tasks without model calls: setting up again")
                    self.drv.setup()
            except Exception:
                fails += 1
                dlog.write(traceback.format_exc())
                say(f"task error ({fails} in a row)")
                if fails >= 4:
                    self.reason = "emulator keeps failing"
                    break
                time.sleep(15)
                if not self.drv.online():
                    if recovered >= 5 or not self.recover():  # seen: the emulator hangs every 30-90 min
                        self.reason = "emulator lost"
                        break
                    recovered += 1
                try:
                    self.drv.setup()
                except Exception:
                    dlog.write(traceback.format_exc())
            if self.since_upload >= UPLOAD_EVERY:
                self.upload()
        else:
            self.reason = "all goals used up"
        say(f"stopping: {self.reason}; {self.done} tasks, ${budget.spent():.4f}")


def write_env(a):
    """.env.local for proxy.py and driver.py from the job's environment (never printed, never uploaded)."""
    env = {k: os.environ[k] for k in ENV_KEYS if os.environ.get(k)}
    env.update(BUDGET_USD=str(a.budget), PERF_DATA=str(DATA))
    p = HERE / ".env.local"
    p.write_text("".join(f"{k}={v}\n" for k, v in env.items()), "utf-8")
    os.chmod(p, 0o600)
    os.environ.update(BUDGET_USD=str(a.budget), PERF_DATA=str(DATA))


if __name__ == "__main__":
    E = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", type=int, default=int(E("JOB", "0")))
    ap.add_argument("--jobs", type=int, default=int(E("JOBS", "1")))
    ap.add_argument("--run-id", default=E("RUN_ID", "manual"))
    ap.add_argument("--minutes", type=float, default=float(E("MINUTES", "25")))
    ap.add_argument("--budget", type=float, default=float(E("JOB_BUDGET", "0.5")))
    ap.add_argument("--upload-only", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", a.run_id):
        sys.exit("run_id may only contain letters, digits and _")
    sys.path.insert(0, str(HERE))
    (DATA / "logs").mkdir(parents=True, exist_ok=True)
    write_env(a)
    import driver
    driver.ADB = shutil.which("adb") or "adb"
    driver.APK_GLOB = str(HERE / "*.apk")
    driver.build_dex = lambda: HERE / "tools" / "ui.dex"
    j = Job(a)
    if a.upload_only:
        prev = json.loads((DATA / "status.json").read_text("utf-8")) if (DATA / "status.json").exists() else {}
        j.done, j.counts, j.reason = prev.get("tasks", 0), prev.get("by_status", {}), prev.get("stop_reason", "")
        j.t0 -= prev.get("minutes_running", 0) * 60
        j.upload()
        sys.exit(0)
    try:
        j.main()
    except Exception:
        j.reason = j.reason or "job error"
        (DATA / "logs" / "job_error.txt").write_text(traceback.format_exc(), "utf-8")
        say("job error (traceback in the uploaded logs)")
    finally:
        j.upload()
