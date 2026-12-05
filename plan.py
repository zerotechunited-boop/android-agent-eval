"""Plan job of the collect workflow (runs on ubuntu-latest before the matrix).
Skips the run (output skip=1) when another collect run is in progress, the HF STOP file exists, or less than MIN_LEFT
USD is left of TOTAL_CAP (laptop_spend.json + every gh/<run>/<job>/spend.json on the raw HF dataset). Otherwise:
job_budget = min(1.5, remaining / jobs); each job gets a different ~15-app shard (mixed categories) of the usable apps in
the private HF dataset zero-performer-apks index.json, plus the built-in apps; goals are written per shard with Luna
(reasoning low): single-app, 2-app and 3-app batches, 15/45/40% simple/moderate/hard, deduped against HF used_goals.txt.
Writes plan_goals.jsonl (each goal has "job") and shards.json; GitHub outputs: skip, matrix, job_budget, run_id.
"""
import json, os, random, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))
import goals as G  # noqa: E402
import proxy  # noqa: E402

E = os.environ.get
TOTAL_CAP, MIN_LEFT, MAX_JOB = float(E("TOTAL_CAP", "92")), 2.0, 1.5
JOBS, SHARD, PER_JOB = int(E("JOBS") or "20"), 15, int(E("GOALS_PER_JOB", "72"))
INSTALL_GB, INSTALLED_PER_APK = float(E("SHARD_INSTALL_GB", "6")), 2.5  # emulator disk is 10 GB; installed size ~2.5x the APK splits
RAW = f"{E('HF_USERNAME')}/zero-performer-raw"
APKS = f"{E('HF_USERNAME')}/zero-performer-apks"
BUILTIN = {"Chrome", "Clock", "Calendar", "Contacts", "Files", "Settings", "Camera", "Photos", "Maps", "YouTube", "Google",
           "Messages", "Phone", "YT Music"}
EXTRA_RULES = ("Use only features that work without logging in (guest mode, skip, 'continue without account'). "
               "Prefer realistic, out-of-the-box daily productivity and professional workflows: filling non-login web forms/calculators/converters in Chrome, using Find in page and multiple tabs efficiently, and combining Chrome with mobile utility/office/finance/reference/note apps. "
               "For 2 or 3 listed apps, each goal must use all of them in one chain (read in one, transform/calculate/compare/record in the next).")


def out(**kv):
    with open(E("GITHUB_OUTPUT") or os.devnull, "a") as f:
        for k, v in kv.items():
            f.write(f"{k}={v}\n")
    print(" ".join(f"{k}={v}" for k, v in kv.items() if k != "matrix"))


def busy():
    """Another collect run queued or in progress (not this one)."""
    repo, me = E("GITHUB_REPOSITORY"), E("GITHUB_RUN_ID")
    n = 0
    for st in ("in_progress", "queued"):
        req = urllib.request.Request(f"https://api.github.com/repos/{repo}/actions/workflows/collect.yml/runs?status={st}",
                                     headers={"Authorization": f"Bearer {E('GH_API_TOKEN')}", "Accept": "application/vnd.github+json"})
        runs = json.loads(urllib.request.urlopen(req, timeout=60).read()).get("workflow_runs", [])
        n += sum(str(r["id"]) != me for r in runs)
    return n


def spend(api):
    from huggingface_hub import hf_hub_download
    total = 0.0
    files = [f for f in api.list_repo_files(RAW, repo_type="dataset")
             if f == "laptop_spend.json" or (f.startswith("gh/") and f.endswith("/spend.json"))]
    for f in files:
        try:
            total += float(json.loads(Path(hf_hub_download(RAW, f, repo_type="dataset", token=E("HF_TOKEN"))).read_text()).get("spent_usd", 0))
        except Exception:
            pass
    return total


def shards(apps, jobs, rng):
    """Category round-robin list, each job a window starting at a different offset -> mixed, different shards."""
    by = {}
    for a in sorted(apps, key=lambda a: rng.random()):
        by.setdefault(a["category"], []).append(a)
    mixed, cats = [], list(by.values())
    while any(cats):
        for c in cats:
            if c:
                mixed.append(c.pop())
    n = len(mixed)
    k = min(SHARD, n)
    def cap(shard):  # keep the shard's installs under INSTALL_GB: skip apps that do not fit, smaller ones later may
        out, used = [], 0.0
        for a in shard:
            mb = float(a.get("size_mb") or 0) * INSTALLED_PER_APK
            if used + mb <= INSTALL_GB * 1000:
                out.append(a)
                used += mb
        return out
    return [cap([mixed[((j * n) // jobs + i) % n] for i in range(k)]) for j in range(jobs)] if n else [[] for _ in range(jobs)]


def main():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=E("HF_TOKEN"))
    run_id = E("RUN_ID") or f"s{time.strftime('%m%d_%H%M', time.gmtime())}"
    if E("FORCE") != "1" and (b := busy()):
        return out(skip=1, matrix="[]", job_budget=0, run_id=run_id, reason=f"{b}_collect_runs_busy")
    if api.file_exists(RAW, "STOP", repo_type="dataset"):
        return out(skip=1, matrix="[]", job_budget=0, run_id=run_id, reason="HF_STOP")
    left = TOTAL_CAP - spend(api)
    if left < MIN_LEFT:
        return out(skip=1, matrix="[]", job_budget=0, run_id=run_id, reason=f"only_{left:.2f}_USD_left")
    job_budget = round(min(MAX_JOB, (left - 0.3) / JOBS), 3)  # 0.3: this plan's goal writing
    try:
        index = json.loads(Path(hf_hub_download(APKS, "index.json", repo_type="dataset", token=E("HF_TOKEN"))).read_text("utf-8"))
    except Exception:
        index = []
    usable = [a for a in index if a.get("ok") and a.get("usable_without_login")]
    rng = random.Random(run_id)
    sh = shards(usable, JOBS, rng)
    builtin = [a for a in json.loads((HERE / "apps.json").read_text("utf-8")) if a["app"] in BUILTIN]
    try:
        used = set(Path(hf_hub_download(RAW, "used_goals.txt", repo_type="dataset", token=E("HF_TOKEN"))).read_text("utf-8").split("\n"))
    except Exception:
        used = set()
    DATA.mkdir(exist_ok=True)
    os.environ.update(BUDGET_USD="1.0", PERF_DATA=str(DATA))
    teacher = proxy.Proxy("plan", DATA, dict(os.environ))
    lock, goals = threading.Lock(), []
    G.SYSTEM = G.SYSTEM.replace("Hard rules:\n", "Hard rules:\n- " + EXTRA_RULES + "\n")

    def batch(args):
        job, size, n = args
        r = random.Random(f"{run_id}-{job}-{size}-{n}-{len(goals)}")
        mine = [{"app": a["name"], "can": a.get("can") or a["category"]} for a in sh[job]]
        first = r.sample(mine or builtin, 1)  # every batch uses at least one shard app; bias multi-app chains toward Chrome + daily/productivity apps
        if size >= 2 and r.random() < 0.45:
            chrome = next((a for a in builtin if a["app"] == "Chrome"), None)
            extra = [a for a in mine if a["app"] != first[0]["app"]] + [a for a in builtin if a["app"] != first[0]["app"] and a["app"] != "Chrome"]
            rest_pick = ([chrome] if chrome and first[0]["app"] != "Chrome" else []) + r.sample(extra, max(0, min(size - 2, len(extra))))
            chosen = first + rest_pick
        else:
            rest = [a for a in (mine if r.random() < 0.6 else mine + builtin) if a["app"] != first[0]["app"]] or builtin
            chosen = first + r.sample(rest, min(size - 1, len(rest)))
        user = G.batch_prompt(chosen, goals, n, r).replace("Chrome is installed too", "Chrome and the built-in apps are installed too")
        if len(chosen) > 1:
            user += ("\nEvery goal (except clarify) must use ALL of these apps in one chain: " + ", ".join(a["app"] for a in chosen) +
                     " (e.g. look up/fill a web form in Chrome or read from one utility app, then compute/save/compare in the next). \"app\" is the app it starts in. Keep simple -> moderate -> hard generalization mix (mostly moderate and hard): a simple chain is ~1 action per app, moderate 2-3, hard 4+ actions.")
        try:
            reply = teacher.teacher([{"role": "system", "content": G.SYSTEM}, {"role": "user", "content": user}],
                                    model=E("LUNA_MODEL"), effort="low", max_tokens=6000)
        except (proxy.BudgetError, proxy.UpstreamError) as ex:
            print(f"job {job}: goal batch failed ({type(ex).__name__})")
            return
        names = [a["app"] for a in chosen]
        with lock:
            for g in G.parse_reply(reply):
                v = G.valid(g, set(names))
                if v and G.norm(v["goal"]) not in used:
                    used.add(G.norm(v["goal"]))
                    v.update(job=job, needs=names, apps_in_goal=size)
                    goals.append(v)

    # per job: 20% single-app, 40% 2-app, 40% 3-app (batches of 12)
    tasks = []
    for j in range(JOBS):
        for size, share in ((1, 0.2), (2, 0.4), (3, 0.4)):
            k = max(1, round(PER_JOB * share / 12))
            tasks += [(j, size, 12)] * k
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(batch, tasks))
    (HERE / "plan_goals.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in goals), "utf-8")
    (HERE / "shards.json").write_text(json.dumps({str(j): [a["pkg"] for a in s] for j, s in enumerate(sh)}), "utf-8")
    spent = round(teacher.budget.spent(), 5)
    if E("DRY") == "1":
        print(f"DRY: {len(goals)} goals, spend ${spent}"); return out(skip=0, matrix=json.dumps(list(range(JOBS))), job_budget=job_budget, run_id=run_id, reason="dry")
    api.upload_file(path_or_fileobj=json.dumps({"spent_usd": spent}).encode(), path_in_repo=f"gh/{run_id}/plan/spend.json",
                    repo_id=RAW, repo_type="dataset", commit_message=f"plan {run_id}")
    api.upload_file(path_or_fileobj="\n".join(sorted(u for u in used if u)).encode(), path_in_repo="used_goals.txt",
                    repo_id=RAW, repo_type="dataset", commit_message=f"used goals {run_id}")
    per = {j: sum(g["job"] == j for g in goals) for j in range(JOBS)}
    print(f"{len(usable)} usable apps, {len(goals)} goals, per job min {min(per.values())} max {max(per.values())}, "
          f"left ${left:.2f}, plan spend ${spent:.3f}")
    out(skip=0 if goals else 1, matrix=json.dumps(list(range(JOBS))), job_budget=job_budget, run_id=run_id, reason="ok")


if __name__ == "__main__":
    main()
