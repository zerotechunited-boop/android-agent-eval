"""Run one GitHub Actions evaluation shard using the local trained 0.8B student (llama-server) + LLM-as-a-judge.

Starts llama-server on 127.0.0.1:8090, starts eval_proxy.py on 127.0.0.1:8081, installs this shard's APKs,
runs all tasks in eval_goals.jsonl for this job, then judges every finished/stuck trajectory using
judge.judge_pending() (LLM-as-a-judge) and generates a per-shard report.
"""
import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
import driver  # noqa: E402
import eval_report  # noqa: E402
import goals as G  # noqa: E402
import job as J  # noqa: E402
import judge  # noqa: E402


def say(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def write_env():
    keys = ["AZURE_BASE_URL", "AZURE_API_KEY", "LUNA_BASE_URL", "LUNA_API_KEY",
            "BACKUP_LUNA_BASE_URL", "BACKUP_LUNA_API_KEY", "LUNA_MODEL", "TERRA_MODEL",
            "LUNA_PRICE", "TERRA_PRICE", "JUDGE_MODEL", "JUDGE_EFFORT", "BUDGET_USD"]
    lines = [f"{k}={os.environ[k]}\n" for k in keys if os.environ.get(k)]
    if not os.environ.get("JUDGE_MODEL"):
        lines.append("JUDGE_MODEL=gpt-6-luna\n")
    if not os.environ.get("JUDGE_EFFORT"):
        lines.append("JUDGE_EFFORT=medium\n")
    if not os.environ.get("BUDGET_USD"):
        lines.append("BUDGET_USD=1.0\n")
    (HERE / ".env.local").write_text("".join(lines), "utf-8")


def ensure_driver_assets(here=HERE, bundle=None):
    """Ensure TinyAgent APK and tools/ui.dex exist locally and wire driver globals before drv.setup()."""
    here = Path(here)
    bundle = Path(bundle) if bundle else None
    dex = here / "tools" / "ui.dex"
    apks = sorted(here.glob("*.apk"))

    if not apks and bundle:
        for p in sorted(bundle.glob("*.apk")):
            dst = here / p.name
            shutil.copy2(p, dst)
            apks.append(dst)
    if not dex.exists() and bundle and (bundle / "tools" / "ui.dex").exists():
        dex.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle / "tools" / "ui.dex", dex)

    # Optional HF fallback if checked-out assets are missing
    if (not apks or not dex.exists()) and os.environ.get("HF_TOKEN") and os.environ.get("HF_USERNAME"):
        try:
            from huggingface_hub import hf_hub_download
            for repo_suffix in ("zero-performer-apks", "zero-performer-raw"):
                repo_id = f"{os.environ['HF_USERNAME']}/{repo_suffix}"
                if not apks:
                    with contextlib.suppress(Exception):
                        p = hf_hub_download(repo_id, "tinyagent-debug.apk", repo_type="dataset", token=os.environ["HF_TOKEN"])
                        dst = here / "tinyagent-debug.apk"
                        shutil.copy2(p, dst)
                        apks = [dst]
                if not dex.exists():
                    with contextlib.suppress(Exception):
                        p = hf_hub_download(repo_id, "tools/ui.dex", repo_type="dataset", token=os.environ["HF_TOKEN"])
                        dex.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, dex)
        except Exception:
            pass

    if not apks:
        raise FileNotFoundError(f"TinyAgent APK (*.apk) not found in {here}")
    if not dex.exists():
        raise FileNotFoundError(f"tools/ui.dex not found at {dex}")

    driver.ADB = shutil.which("adb") or driver.ADB
    driver.APK_GLOB = str(here / "*.apk")
    driver.build_dex = lambda p=dex: p
    return apks[0], dex


def wait_proxy(port=8081, proc=None, timeout_s=20):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"eval_proxy exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(f"eval_proxy did not become healthy on 127.0.0.1:{port} within {timeout_s}s")


def start_llama(model_path, bin_dir, port=8090, threads=3):
    srv = Path(bin_dir) / "llama-server"
    env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    log = open(DATA / "logs" / "llama_server.log", "a", encoding="utf-8")
    proc = subprocess.Popen(
        [str(srv), "-m", str(model_path), "--host", "127.0.0.1", "--port", str(port), "-c", "2048", "-t", str(threads), "-np", "1"],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
    )
    t0 = time.time()
    while time.time() - t0 < 120:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    say(f"llama-server ready on 127.0.0.1:{port} in {time.time()-t0:.1f}s")
                    return proc
        except Exception:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError("llama-server did not become healthy within 120s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", type=int, default=int(os.environ.get("JOB", "0")))
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", "20")))
    ap.add_argument("--eval-id", default=os.environ.get("EVAL_ID", "eval"))
    ap.add_argument("--minutes", type=int, default=int(os.environ.get("MINUTES", "180")))
    ap.add_argument("--goals", default=os.environ.get("GOALS_FILE", "eval_goals.jsonl"))
    ap.add_argument("--shards", default=os.environ.get("SHARDS_FILE", "eval_shards.json"))
    ap.add_argument("--bundle", default=str(HERE / "eval_bundle"))
    ap.add_argument("--judge-reserve-min", type=int, default=20)
    a = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "logs").mkdir(exist_ok=True)
    (DATA / "calls").mkdir(exist_ok=True)
    (DATA / "final").mkdir(exist_ok=True)
    write_env()

    bundle = Path(a.bundle)
    llama_proc = start_llama(bundle / "model.gguf", bundle / "bin", port=8090, threads=max(2, (os.cpu_count() or 4) - 1))
    proxy_log = open(DATA / "logs" / "eval_proxy.log", "a", encoding="utf-8")
    proxy_proc = subprocess.Popen(
        [sys.executable, str(HERE / "eval_proxy.py"), "--port", "8081", "--name", f"eval-{a.eval_id}-{a.job}",
         "--data", str(DATA), "--student-url", "http://127.0.0.1:8090/v1"],
        stdout=proxy_log,
        stderr=subprocess.STDOUT,
    )
    wait_proxy(8081, proc=proxy_proc, timeout_s=20)

    class EvalDriver(driver.Driver):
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

    try:
        apk_path, dex_path = ensure_driver_assets(HERE, bundle)
        say(f"driver assets ready: apk={apk_path.name} dex={dex_path.name} adb={driver.ADB}")
        jhelper = J.Job(argparse.Namespace(job=a.job, jobs=a.jobs, run_id=a.eval_id, minutes=a.minutes,
                                           budget=1.0, emus=1, goals=a.goals))
        drv = EvalDriver("emulator-5554", 8081, data=DATA, log=say)
        for attempt in range(4):
            try:
                drv.setup()
                break
            except driver.DeviceError as ex:
                if attempt == 3:
                    raise
                say(f"drv.setup() transient error ({ex}), retrying ({attempt + 1}/3)")
                time.sleep(20)
                with contextlib.suppress(Exception):
                    drv.sh("input keyevent 4; input keyevent 3")

        shards_path = Path(a.shards) if Path(a.shards).exists() else (HERE / a.shards)
        if shards_path.exists() and shards_path.resolve() != (HERE / "shards.json").resolve():
            (HERE / "shards.json").write_text(shards_path.read_text("utf-8"), "utf-8")
        try:
            jhelper.install_shard({"serial": "emulator-5554", "tag": ""})
        except Exception as ex:
            say(f"apk install warning (continuing with installed apps): {ex}")

        apps = json.loads((HERE / "apps.json").read_text("utf-8"))
        pkg_to_name = {x["pkg"]: x["app"] for x in apps}
        try:
            from huggingface_hub import hf_hub_download
            idx = json.loads(Path(hf_hub_download(f"{os.environ['HF_USERNAME']}/zero-performer-apks", "index.json",
                                                  repo_type="dataset", token=os.environ["HF_TOKEN"])).read_text("utf-8"))
            pkg_to_name.update({x["pkg"]: x["name"] for x in idx if x.get("pkg") and x.get("name")})
        except Exception:
            pass

        launch, _ = drv.installed()
        installed = {pkg_to_name[p] for p in launch if p in pkg_to_name}
        say(f"installed recognized apps: {len(installed)}")

        goals_path = Path(a.goals) if Path(a.goals).exists() else (HERE / a.goals)
        all_goals = G.load(goals_path)
        mine = [g for g in all_goals if g.get("job") == a.job and (set(g.get("needs") or []) | {g["app"]}) <= installed]
        say(f"running {len(mine)} eval goals (deadline {a.minutes - a.judge_reserve_min} min)")

        deadline = time.time() + max(10, a.minutes - a.judge_reserve_min) * 60
        for g in mine:
            if time.time() + 480 > deadline:
                say("eval time cap reached before judge reserve")
                break
            tid = f"{g['id']}-eval-{a.job}-{int(time.time())}"
            if g.get("bucket") == "onboarding_recovery":
                pkg = next((k for k, v in pkg_to_name.items() if v == g["app"]), None)
                if pkg and pkg not in driver.NO_CLEAR:
                    with contextlib.suppress(Exception):
                        drv.sh(f"pm clear {pkg} >/dev/null")
            with contextlib.suppress(Exception):
                urllib.request.urlopen(urllib.request.Request(
                    "http://127.0.0.1:8081/control/task",
                    data=json.dumps({"task_id": tid, "goal": g["goal"], "difficulty": g["difficulty"]}).encode(),
                    headers={"Content-Type": "application/json"},
                ), timeout=5)
            try:
                res = drv.run_task(tid, g["goal"])
            except Exception as ex:
                res = {"status": "driver: device error", "seconds": 0, "wall_s": 0, "asks": [], "touched": []}
                say(f"task failed ({ex}); re-running setup")
                with contextlib.suppress(Exception):
                    drv.setup()
            finally:
                with contextlib.suppress(Exception):
                    urllib.request.urlopen(urllib.request.Request(
                        "http://127.0.0.1:8081/control/end", data=b"{}", headers={"Content-Type": "application/json"}
                    ), timeout=5)
                rows = [c for f in (DATA / "calls").glob("*.jsonl") for c in G.load(f) if c.get("task_id") == tid]
                row = {
                    "task_id": tid, "goal_id": g["id"], "emu": "eval1", "app": g["app"], "category": g["category"],
                    "difficulty": g["difficulty"], "goal": g["goal"], "status": res["status"],
                    "seconds": res["seconds"], "wall_s": res["wall_s"], "calls": len(rows),
                    "acts": sum(r.get("type") == "ACT" for r in rows),
                    "errors": sum(bool(r.get("error")) for r in rows),
                    "look_fallbacks": sum(bool(r.get("look_fallback")) for r in rows),
                    "usd": 0.0, "asks": res.get("asks", []), "touched": res.get("touched", []),
                    "ts": round(time.time(), 1), "source": "gh_eval", "eval_id": a.eval_id, "job": a.job,
                }
                with open(DATA / "results.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                say(f"{tid} status={res['status']} acts={row['acts']} look_fb={row['look_fallbacks']}")
            drv.clean_after(res.get("touched") or [], tid)

        # LLM-as-a-judge pass on all evaluated trajectories
        say("running LLM-as-a-judge over shard trajectories...")
        n_judged = judge.judge_pending(threads=4, log=say, data=DATA)
        say(f"LLM judge finished: {n_judged} verdicts written")
        eval_report.analyze(DATA, out_json=DATA / "eval_report.json", out_md=DATA / "eval_report.md", log=say)

        # Upload shard results + verdicts to HF
        try:
            from huggingface_hub import HfApi
            hf = HfApi(token=os.environ["HF_TOKEN"])
            repo = f"{os.environ['HF_USERNAME']}/zero-performer-raw"
            hf.upload_folder(
                repo_id=repo, repo_type="dataset", folder_path=str(DATA),
                path_in_repo=f"evals/{a.eval_id}/{a.job}",
                allow_patterns=["results.jsonl", "verdicts.jsonl", "calls/*", "final/*", "spend.json", "eval_report.*", "logs/*"],
                commit_message=f"eval {a.eval_id}/{a.job}",
            )
        except Exception as ex:
            say(f"HF upload warning: {ex}")
    finally:
        for p in (proxy_proc, llama_proc):
            with contextlib.suppress(Exception):
                p.terminate()


if __name__ == "__main__":
    main()
