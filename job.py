"""One collection job on a GitHub Actions runner (one or two emulators):  python job.py   (settings from env, see collect.yml)

Writes .env.local from the job's environment (secrets), starts one proxy.py per emulator on 127.0.0.1:8081+i (the app
reaches it over `adb reverse`), sets the emulators up with driver.py, then runs goals from this job's shard of the goals
file (GOALS_FILE, default goals.jsonl) until the time is up (MINUTES), the job budget (JOB_BUDGET, one ledger shared by
the job's proxies) is used up, or a stop is requested (HF file STOP or repo variable COLLECT_STOP).
EMUS=2 runs a second emulator (AVD test2, a copy of the action's AVD "test", port 5556) next to the first; both take
goals from the same shard. Data goes to data/ and is uploaded to the private HF dataset every UPLOAD_EVERY tasks and at
the end:  <HF_USERNAME>/zero-performer-raw/gh/<RUN_ID>/<JOB>/.   python job.py --upload-only  just uploads.
Console output: task id, status, seconds and cost per task, plus start and stop lines. Nothing from the screen.
"""
import argparse, contextlib, json, os, random, re, shutil, subprocess, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PORT, SERIAL = 8081, "emulator-5554"  # emulator i: port PORT + i, serial emulator-<5554 + 2i>
EMU_RAM, EMU_CORES = {1: 3072, 2: 2560}, {1: 3, 2: 2}  # per emulator, by emulators per runner (collect.yml uses the same)
ENV_KEYS = ["AZURE_BASE_URL", "AZURE_API_KEY", "LUNA_BASE_URL", "LUNA_API_KEY",
            "BACKUP_LUNA_BASE_URL", "BACKUP_LUNA_API_KEY", "LUNA_MODEL", "TERRA_MODEL", "LUNA_PRICE",
            "TERRA_PRICE", "LUNA_PLAN_EFFORT", "LUNA_ACT_EFFORT", "TERRA_PLAN_EFFORT", "TERRA_ACT_EFFORT",
            "TERRA_LOOK_EFFORT", "TERRA_FALLBACK_STUCK_EFFORT", "TERRA_ALL_ACT", "TERRA_STUCK_EFFORT"]
TASK_MAX_S = 600  # a task never takes longer (driver timeout 480 s + stop wait 90 s + cleanup): no new task this close to the end
UPLOAD_EVERY = 35
BUDGET_MARGIN = 0.08  # USD left in the job budget below which no new task starts (a hard task can cost this much)
PATTERNS = ["calls/*", "results.jsonl", "final/*", "images/*", "spend.json", "status.json", "emu.json", "logs/*"]


def say(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def sdk():
    return Path(os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT") or "/usr/local/lib/android/sdk")


def avd_home():
    """The folder with the action's AVD 'test' (test.ini)."""
    for d in (os.environ.get("ANDROID_AVD_HOME"), Path.home() / ".android" / "avd",
              Path(os.environ.get("ANDROID_EMULATOR_HOME") or Path.home() / ".android") / "avd", Path.home() / ".config" / ".android" / "avd"):
        if d and (Path(d) / "test.ini").exists():
            return Path(d)
    raise RuntimeError("AVD 'test' not found")


def clone_avd(name, ram, cores):
    """A new AVD <name> with the config of 'test' (same system image; its own, fresh user data)."""
    home = avd_home()
    dst = home / f"{name}.avd"
    dst.mkdir(exist_ok=True)
    cfg = [l for l in (home / "test.avd" / "config.ini").read_text("utf-8").splitlines()
           if not l.startswith(("hw.ramSize", "hw.cpu.ncore", "AvdId", "avd.ini.displayname", "hw.sdCard", "sdcard."))]
    (dst / "config.ini").write_text("\n".join(cfg + [f"hw.ramSize={ram}", f"hw.cpu.ncore={cores}", f"AvdId={name}",
                                                     f"avd.ini.displayname={name}", "hw.sdCard=no"]) + "\n", "utf-8")
    (home / f"{name}.ini").write_text((home / "test.ini").read_text("utf-8").replace("test.avd", f"{name}.avd"), "utf-8")


def emulator_cmd(avd, port, ram, cores, wipe=False):
    return [str(sdk() / "emulator" / "emulator"), "-avd", avd, "-port", str(port), "-no-window", "-gpu", "swiftshader_indirect",
            "-no-snapshot", "-noaudio", "-no-boot-anim", "-camera-back", "emulated", "-camera-front", "emulated",
            "-memory", str(ram), "-cores", str(cores)] + (["-wipe-data"] if wipe else [])


class Job:
    def __init__(self, a):
        self.a, self.t0 = a, time.time()
        self.name = f"gh-{a.run_id}-{a.job}"
        self.repo = f"{os.environ['HF_USERNAME']}/zero-performer-raw"
        from huggingface_hub import HfApi
        self.hf = HfApi(token=os.environ["HF_TOKEN"])
        self.done, self.since_upload, self.reason, self.var_warned = 0, 0, "", False
        self.counts, self.apps = {}, None
        self.lock, self.up_lock = threading.Lock(), threading.Lock()  # counters, results, goals / one upload at a time
        n = max(1, a.emus)
        self.ram, self.cores = EMU_RAM.get(n, 2048), EMU_CORES.get(n, 2)
        self.emus = [{"i": i, "serial": f"emulator-{5554 + 2 * i}", "port": PORT + i, "avd": "test" if i == 0 else f"test{i + 1}",
                      "name": self.name if i == 0 else f"{self.name}-e{i + 1}", "tag": "" if i == 0 else f"_e{i + 1}",
                      "reason": ""} for i in range(n)]

    # ---- upload and stop checks
    def status(self):
        import proxy
        b = proxy.Budget(DATA, self.a.budget)
        s = {"run_id": self.a.run_id, "job": self.a.job, "jobs": self.a.jobs, "emus": len(self.emus), "tasks": self.done,
             "by_status": self.counts, "spent_usd": round(b.spent(), 5) if DATA.exists() else 0, "budget_usd": self.a.budget,
             "minutes_running": round((time.time() - self.t0) / 60, 1), "stop_reason": self.reason,
             "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "status.json").write_text(json.dumps(s, indent=1), "utf-8")
        return s

    def upload(self, wait=True):
        if not DATA.exists() or not self.up_lock.acquire(blocking=wait):
            return False
        try:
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
        finally:
            self.up_lock.release()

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

    # ---- proxies
    def health(self, e):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{e['port']}/health", timeout=5) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def ensure_proxy(self, e):
        if self.health(e):
            return
        say(f"starting proxy{e['tag']}")
        out = open(DATA / "logs" / f"proxy{e['tag']}.log", "a", encoding="utf-8")
        e["proxy"] = subprocess.Popen([sys.executable, str(HERE / "proxy.py"), "--port", str(e["port"]), "--name", e["name"]],
                                      stdout=out, stderr=subprocess.STDOUT, cwd=HERE)
        for _ in range(40):
            time.sleep(0.5)
            if self.health(e):
                return
        raise RuntimeError("proxy did not start")

    def control(self, e, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{e['port']}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()

    # ---- emulators
    def shard_apps(self):
        """This job's shard from shards.json (plan job) -> index.json rows; the APK splits are downloaded once."""
        p = HERE / "shards.json"
        if not p.exists():
            return []
        from huggingface_hub import snapshot_download
        pkgs = json.loads(p.read_text("utf-8")).get(str(self.a.job), [])
        repo = f"{os.environ['HF_USERNAME']}/zero-performer-apks"
        if not (HERE / "shard_apks").exists():
            snapshot_download(repo, repo_type="dataset", token=os.environ["HF_TOKEN"], local_dir=str(HERE / "shard_apks"),
                              allow_patterns=["index.json"] + [f"apks/{k}/*" for k in pkgs])
        index = {r["pkg"]: r for r in json.loads((HERE / "shard_apks" / "index.json").read_text("utf-8"))}
        return [index[k] for k in pkgs if k in index]

    def install_shard(self, e):
        """adb install-multiple every shard app on this emulator; failures are skipped."""
        import driver
        ok = 0
        for r in self.shard_apps():
            files = sorted(str(f) for f in (HERE / "shard_apks" / "apks" / r["pkg"]).glob("*.apk"))
            if not files:
                continue
            p = subprocess.run([driver.ADB, "-s", e["serial"], "install-multiple", "-r", "-g", *files],
                               capture_output=True, text=True, timeout=600)
            ok += "Success" in p.stdout
            if "Success" not in p.stdout:
                say(f"install {r['pkg']} failed: {(p.stdout + p.stderr).strip()[-120:]}")
        say(f"emulator{e['tag']}: {ok} shard apps installed")

    def setup(self, e):
        e["drv"].setup()
        try:
            self.install_shard(e)
        except Exception as ex:
            say(f"shard install error: {type(ex).__name__}")
        if self.apps is None:
            launch, pkgs = e["drv"].installed()
            apps = json.loads((HERE / "apps.json").read_text("utf-8")) + [{"app": r["name"], "pkg": r["pkg"]} for r in self.shard_apps()]
            self.apps = {a["app"] for a in apps if a.get("pkg") in pkgs}
            self.pkg_map = {a["app"]: a["pkg"] for a in apps if a.get("pkg") in pkgs}
            (DATA / "emu.json").write_text(json.dumps({"apps": sorted(self.apps), "launcher_packages": launch}, indent=1), "utf-8")
            say(f"apps installed: {', '.join(sorted(self.apps))}")

    def start_extra(self, e):
        """Create and boot emulator i >= 1 (the action started emulator 0). -> True when it booted."""
        clone_avd(e["avd"], self.ram, self.cores)
        return self.launch(e, wipe=True)

    def launch(self, e, wipe=False):
        out = open(DATA / "logs" / f"emulator{e['tag'] or '_e1'}.log", "a")
        subprocess.Popen(emulator_cmd(e["avd"], 5554 + 2 * e["i"], self.ram, self.cores, wipe), stdout=out,
                         stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < 900:
            time.sleep(15)
            if e["drv"].online():
                time.sleep(30)
                e["drv"].sh("settings put global window_animation_scale 0; settings put global transition_animation_scale 0; "
                            "settings put global animator_duration_scale 0")
                say(f"emulator{e['tag']} up after {int(time.time() - t0)} s")
                return True
        return False

    def recover(self, e):
        """The emulator went offline: restart adb (one emulator) or reconnect it (two), then the emulator itself.
        -> True when it is back."""
        import driver
        say(f"emulator{e['tag']} offline: restarting adb")
        if len(self.emus) == 1:
            for cmd in (["kill-server"], ["start-server"]):
                subprocess.run([driver.ADB, *cmd], capture_output=True, timeout=60)
        else:  # a restarted adb server would drop the other emulator's task too
            subprocess.run([driver.ADB, "reconnect", "offline"], capture_output=True, timeout=60)
        time.sleep(15)
        if e["drv"].online():
            return True
        say(f"restarting emulator{e['tag']}")
        with contextlib.suppress(Exception):
            subprocess.run([driver.ADB, "-s", e["serial"], "emu", "kill"], capture_output=True, timeout=30)
        time.sleep(10)
        pattern = "qemu-system" if len(self.emus) == 1 else f"qemu-system.*-avd {e['avd']}( |$)"
        subprocess.run(["pkill", "-9", "-f", pattern], capture_output=True)
        return self.launch(e)

    # ---- goals
    def shard(self, job=None, quiet=False):
        """Goals of one job's shard (default: this job's) that use installed apps, in that job's run order."""
        job = self.a.job if job is None else job
        goals = [json.loads(l) for l in (HERE / self.a.goals).read_text("utf-8").splitlines() if l.strip()]
        mine = [g for i, g in enumerate(goals) if g.get("job", i % self.a.jobs) == job]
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

    def next_goal(self):
        with self.lock:  # the emulators share one generator
            if self.goal_iter is None:
                self.goal_iter = self.goals()
            return next(self.goal_iter, None)

    # ---- tasks
    def run_one(self, e, g):
        import driver
        task_id = f"{g['id']}-{e['name']}-{int(time.time())}"
        if g.get("bucket") == "onboarding_recovery":
            pkg = getattr(self, "pkg_map", {}).get(g["app"])
            if pkg and pkg not in driver.NO_CLEAR:
                with contextlib.suppress(Exception):
                    e["drv"].sh(f"pm clear {pkg} >/dev/null")
        self.control(e, "/control/task", {"task_id": task_id, "goal": g["goal"], "difficulty": g["difficulty"]})
        res = {"status": "driver: error", "seconds": 0, "wall_s": 0, "asks": []}
        try:
            res = e["drv"].run_task(task_id, g["goal"])
        except driver.DeviceError:
            res["status"] = "driver: device error"
            raise
        finally:
            try:
                self.control(e, "/control/end", {})
            except OSError:
                pass
            p = DATA / "calls" / f"{e['name']}.jsonl"
            rows = []
            for l in (p.read_text("utf-8").splitlines() if p.exists() else []):
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("task_id") == task_id:
                    rows.append(r)
            row = {"task_id": task_id, "goal_id": g["id"], "emu": e["name"], "app": g["app"], "category": g["category"],
                   "difficulty": g["difficulty"], "goal": g["goal"], "status": res["status"], "seconds": res["seconds"],
                   "wall_s": res["wall_s"], "calls": len(rows), "acts": sum(r["type"] == "ACT" for r in rows),
                   "errors": sum(bool(r.get("error")) for r in rows), "usd": round(sum(r.get("cost_usd") or 0 for r in rows), 5),
                   "asks": res["asks"], "touched": res.get("touched", []), "ts": round(time.time(), 1),
                   "source": "gh", "run_id": self.a.run_id, "job": self.a.job}
            for k in ("bucket", "infeasible", "routes", "keypoints"):
                if k in g:
                    row[k] = g[k]
            st = re.sub(r"[^\w :.-]", "", res["status"])[:40]
            with self.lock:
                with open(DATA / "results.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.done += 1
                self.since_upload += 1
                self.counts[st] = self.counts.get(st, 0) + 1
            say(f"{task_id} {st} {res['seconds']}s {row['acts']} ACT ${row['usd']}")
        e["drv"].clean_after(res.get("touched") or [], task_id)
        return row

    def worker(self, e, deadline, budget):
        """Runs goals on one emulator until a stop condition; sets e["reason"]."""
        dlog = e["dlog"]
        if e["i"] > 0:
            if not self.start_extra(e):
                e["reason"] = "second emulator did not boot"
                return
            for attempt in range(8):
                try:
                    self.setup(e)
                    break
                except Exception:
                    dlog.write(traceback.format_exc())
                    say(f"setup{e['tag']} failed, attempt {attempt + 1}")
                    time.sleep(45)
            else:
                e["reason"] = "emulator setup failed"
                return
        fails, idle, recovered = 0, 0, 0
        while True:
            if time.time() + TASK_MAX_S > deadline:
                e["reason"] = "time is up"
                break
            if budget.stopped() or budget.spent() > self.a.budget - BUDGET_MARGIN:
                e["reason"] = "job budget reached"
                break
            why = self.stop_requested()
            if why:
                e["reason"] = f"stop requested ({why})"
                break
            g = self.next_goal()
            if g is None:
                e["reason"] = "all goals used up"
                break
            try:
                self.ensure_proxy(e)
                row = self.run_one(e, g)
                fails = 0
                # A task that ends without any model call (seen: the app could not reach the proxy) wastes a goal:
                # set up again after 3 in a row, give up after 6.
                idle = idle + 1 if row["calls"] == 0 else 0
                if idle >= 6:
                    e["reason"] = "tasks end without model calls"
                    break
                if idle == 3:
                    say(f"3 tasks without model calls{e['tag']}: setting up again")
                    e["drv"].setup()
            except Exception:
                fails += 1
                dlog.write(traceback.format_exc())
                say(f"task error{e['tag']} ({fails} in a row)")
                if fails >= 4:
                    e["reason"] = "emulator keeps failing"
                    break
                time.sleep(15)
                if not e["drv"].online():
                    if recovered >= 5 or not self.recover(e):  # seen: the emulator hangs every 30-90 min
                        e["reason"] = "emulator lost"
                        break
                    recovered += 1
                try:
                    e["drv"].setup()
                except Exception:
                    dlog.write(traceback.format_exc())
            if self.since_upload >= UPLOAD_EVERY:
                self.upload(wait=False)

    def main(self):
        import driver, proxy
        say(f"job {self.a.job}/{self.a.jobs} run {self.a.run_id}: {self.a.minutes} min, budget ${self.a.budget}, "
            f"{len(self.emus)} emulator(s)")
        deadline = self.t0 + self.a.minutes * 60
        budget = proxy.Budget(DATA, self.a.budget)
        self.goal_iter = None

        class GhDriver(driver.Driver):
            """The app reaches the proxy over `adb reverse` at 127.0.0.1 instead of 10.0.2.2: on some runners the
            emulator could not connect to 10.0.2.2 at all (every call failed, tasks ended "stopped")."""
            def prefs_xml(self):
                return super().prefs_xml().replace("10.0.2.2", "127.0.0.1")

            def reverse(self):
                if f"tcp:{self.port}" not in self.adb("reverse", "--list"):
                    self.adb("reverse", f"tcp:{self.port}", f"tcp:{self.port}")

            def setup(self):
                self.reverse()
                super().setup()

            def ready(self):
                super().ready()
                self.reverse()

        for e in self.emus:
            self.ensure_proxy(e)
            e["dlog"] = dlog = open(DATA / "logs" / f"driver{e['tag']}.log", "a", encoding="utf-8")
            e["drv"] = GhDriver(e["serial"], e["port"], env=dict(os.environ), data=DATA,
                                log=lambda m, d=dlog: (d.write(time.strftime("%H:%M:%S ") + m + "\n"), d.flush()))
        first = self.emus[0]
        for attempt in range(8):  # right after boot the system UI can still be settling (seen: "could not open the chat")
            try:
                self.setup(first)
                break
            except Exception:
                first["dlog"].write(traceback.format_exc())
                say(f"setup failed, attempt {attempt + 1}")
                time.sleep(45)
                with contextlib.suppress(Exception):
                    first["drv"].sh("input keyevent 4; input keyevent 3")
        else:
            self.reason = "emulator setup failed"
            return
        threads = [threading.Thread(target=self.worker, args=(e, deadline, budget)) for e in self.emus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.reason = "; ".join(f"emu{e['i'] + 1}: {e['reason']}" for e in self.emus) if len(self.emus) > 1 else first["reason"]
        say(f"stopping: {self.reason}; {self.done} tasks, ${budget.spent():.4f}")
        for e in self.emus[1:]:
            with contextlib.suppress(Exception):
                subprocess.run([driver.ADB, "-s", e["serial"], "emu", "kill"], capture_output=True, timeout=30)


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
    ap.add_argument("--emus", type=int, default=int(E("EMUS") or "1"))
    ap.add_argument("--goals", default=E("GOALS_FILE") or "goals.jsonl")
    ap.add_argument("--upload-only", action="store_true")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", a.run_id):
        sys.exit("run_id may only contain letters, digits and _")
    if not re.fullmatch(r"[\w-]+\.jsonl", a.goals) or a.emus not in (1, 2):
        sys.exit("goals must be a .jsonl file name in the repo; emus must be 1 or 2")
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
