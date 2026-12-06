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
import task_round as TR  # noqa: E402

E = os.environ.get
TOTAL_CAP, JUDGE_RESERVE = float(E("TOTAL_CAP", "92")), float(E("JUDGE_RESERVE", "10.0"))
MIN_LEFT, MAX_JOB, MAX_RUN_USD = float(E("MIN_LEFT", "6.0")), float(E("MAX_JOB", "1.5")), float(E("MAX_RUN_USD", "15.0"))
JOBS, SHARD, PER_JOB = int(E("JOBS") or "20"), int(E("SHARD_SIZE", "16")), int(E("GOALS_PER_JOB", "180"))
INSTALL_GB, INSTALLED_PER_APK = float(E("SHARD_INSTALL_GB", "6")), 2.5  # emulator disk is 10 GB; installed size ~2.5x the APK splits
RAW = f"{E('HF_USERNAME')}/zero-performer-raw"
APKS = f"{E('HF_USERNAME')}/zero-performer-apks"
BUILTIN = {"Chrome", "Clock", "Calendar", "Contacts", "Files", "Settings", "Camera", "Photos", "Maps", "YouTube", "Google",
           "Messages", "Phone", "YT Music"}
CURATED_BASE_NON_BUILTIN = {
    "AccuWeather", "Airbnb", "Arts & Culture", "BBC News", "Calculator", "Cricbuzz", "Docs", "ESPN",
    "Google Earth", "Google News", "Habits", "IMDb", "Keep", "Merriam-Webster", "Myntra", "Play Books",
    "Shazam", "Snapseed", "Speedtest", "Tasks", "Tasty", "The Weather Channel", "Translate", "Tripadvisor",
    "Unit Converter", "VLC", "Wikipedia", "Yahoo Finance",
}
CHAIN_PACKS = (
    ("Calculator", "Unit Converter", "Wikipedia", "Keep"),
    ("Calculator", "Unit Converter", "Docs", "Translate"),
    ("Calculator", "Wikipedia", "Keep", "Tasks"),
    ("Unit Converter", "Wikipedia", "Keep", "Docs"),
)
PRIORITY_UNDER_COVERED = {
    "Water Reminder", "Water Reminder - Remind Drink ", "Zip Extractor - UnZIP & UnRAR", "AZIP Master: ZIP / RAR, Unzip",
    "Simple notepad notes", "QR & Barcode Scanner", "QR Scanner・Barcode Scanner App", "Perplexity", "Udemy",
    "Booking.com", "Headspace", "Money Tracker-Expense & Budget", "Prime Video", "Flipkart", "HERE WeGo", "AP News",
    "Currency converter offline", "Organic Maps", "Agoda", "Blinkit", "Reuters", "OneNote", "Word",
    "AccuWeather", "ESPN", "Tasks", "Netflix", "Play Books", "Myntra", "The Weather Channel", "Yahoo Finance",
    "Merriam-Webster", "Snapseed", "Habits", "Speedtest", "BBC News", "Google News", "VLC",
}
EXTRA_RULES = ("Use only features that work without logging in (guest mode, skip, 'continue without account'). "
               "Cover key performer skills: (1) realistic out-of-the-box Chrome workflows (non-login forms/calculators/converters, Find in page, multi-tab comparison) chained with mobile productivity/utility/office/finance/reference/note apps; "
               "(2) horizontal swiping (scroll left/right across tabs, carousels, calendars, photos), notification shade checks, deep scroll_find, and settings_toggle; "
               "(3) onboarding/permission dialog recovery (guest mode / skip / Device files only). "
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
    files = [f for f in api.list_repo_files(RAW, repo_type="dataset")
             if f == "laptop_spend.json" or (f.startswith("gh/") and f.endswith("/spend.json"))]

    def read_one(f):
        try:
            p = hf_hub_download(RAW, f, repo_type="dataset", token=E("HF_TOKEN"))
            return float(json.loads(Path(p).read_text("utf-8")).get("spent_usd", 0))
        except Exception:
            return 0.0

    with ThreadPoolExecutor(8) as ex:
        return sum(ex.map(read_one, files))


def shards(apps, jobs, rng):
    """Category round-robin prioritizing under-covered apps, plus rotating 4-app chain anchors per job under INSTALL_GB."""
    by_name = {a["name"]: a for a in apps}
    prio, rest = {}, {}
    for a in sorted(apps, key=lambda x: rng.random()):
        dst = prio if a["name"] in PRIORITY_UNDER_COVERED else rest
        dst.setdefault(a["category"], []).append(a)

    def weave(groups):
        out, cols = [], list(groups.values())
        while any(cols):
            for c in cols:
                if c:
                    out.append(c.pop())
        return out

    mixed = weave(prio) + weave(rest)
    n = len(mixed)
    out_shards = []
    for j in range(jobs):
        pack = [by_name[name] for name in CHAIN_PACKS[j % len(CHAIN_PACKS)] if name in by_name]
        start = (j * n) // max(1, jobs) if n else 0
        ordered = pack + [mixed[(start + i) % n] for i in range(n)]
        shard, used_mb, seen_pkg = [], 0.0, set()
        for a in ordered:
            pkg = a.get("pkg")
            if pkg in seen_pkg:
                continue
            mb = float(a.get("size_mb") or 0) * INSTALLED_PER_APK
            if used_mb + mb <= INSTALL_GB * 1000:
                shard.append(a)
                used_mb += mb
                seen_pkg.add(pkg)
                if len(shard) >= SHARD:
                    break
        out_shards.append(shard)
    return out_shards


def _assign_curated_goals(builtin, usable, sh, idx_path, used, per_job, jobs, rng):
    """Build verified offline gap goals from task_round.py (excluding signed-in laptop tasks) and assign to eligible shards."""
    base_apps = builtin + [
        {"app": r["name"], "pkg": r["pkg"], "can": r.get("can") or r["category"]}
        for r in usable
        if r["name"] in CURATED_BASE_NON_BUILTIN and r["name"] not in BUILTIN
    ]
    res = TR.build_round(apps=base_apps, existing_paths=[], seed=rng.randint(1, 10**6), index_path=idx_path)
    pool = [g for g in res["goals"] if g.get("bucket") != "laptop_signed_in"] + list(res["extra_goals"])
    rng.shuffle(pool)

    job_app_names = [BUILTIN | {a["name"] for a in s} for s in sh]
    curated, counts = [], [0] * jobs
    cap_per_job = max(1, per_job // 2)
    for g in pool:
        if "{TEST_EMAIL}" in g.get("goal", ""):
            continue
        nrm = G.norm(g["goal"])
        if nrm in used:
            continue
        req = set(g.get("needs") or []) | {g["app"]}
        elig = [j for j in range(jobs) if counts[j] < cap_per_job and req <= job_app_names[j]]
        if not elig:
            continue
        j = min(elig, key=lambda idx: (counts[idx], rng.random()))
        used.add(nrm)
        row = dict(g)
        row.update(job=j, needs=sorted(req), apps_in_goal=len(req))
        curated.append(row)
        counts[j] += 1
    return curated, counts


def main():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi(token=E("HF_TOKEN"))
    run_id = E("RUN_ID") or f"s{time.strftime('%m%d_%H%M', time.gmtime())}"
    if E("FORCE") != "1" and (b := busy()):
        return out(skip=1, matrix="[]", job_budget=0, run_id=run_id, reason=f"{b}_collect_runs_busy")
    if api.file_exists(RAW, "STOP", repo_type="dataset"):
        return out(skip=1, matrix="[]", job_budget=0, run_id=run_id, reason="HF_STOP")
    spent_total = spend(api)
    left = TOTAL_CAP - spent_total - JUDGE_RESERVE
    if left < MIN_LEFT:
        return out(skip=1, matrix="[]", job_budget=0, run_id=run_id,
                   reason=f"only_{left:.2f}_USD_left_before_judge_reserve")
    run_cap = min(left, MAX_RUN_USD)
    plan_pad = min(0.35, run_cap * 0.1)
    job_budget = round(min(MAX_JOB, max(0.05, (run_cap - plan_pad) / JOBS)), 3)  # reserve plan goal writing + judge reserve
    idx_local = None
    try:
        idx_local = hf_hub_download(APKS, "index.json", repo_type="dataset", token=E("HF_TOKEN"))
        index = json.loads(Path(idx_local).read_text("utf-8"))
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
    curated_goals, job_counts = _assign_curated_goals(builtin, usable, sh, idx_local, used, PER_JOB, JOBS, rng)
    os.environ.update(BUDGET_USD="1.0", PERF_DATA=str(DATA))
    teacher = proxy.Proxy("plan", DATA, dict(os.environ))
    lock, goals = threading.Lock(), list(curated_goals)
    if EXTRA_RULES not in G.SYSTEM:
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
        with lock:
            snap = list(goals)
        user = G.batch_prompt(chosen, snap, n, r).replace("Chrome is installed too", "Chrome and the built-in apps are installed too")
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

    # fill each job from curated_count[j] up to PER_JOB: 20% single-app, 40% 2-app, 40% 3-app (batches of 12)
    tasks = []
    for j in range(JOBS):
        rem = max(0, PER_JOB - job_counts[j])
        if not rem:
            continue
        for size, share in ((1, 0.2), (2, 0.4), (3, 0.4)):
            k = max(1, round(rem * share / 12))
            tasks += [(j, size, 12)] * k
    with ThreadPoolExecutor(10) as ex:
        list(ex.map(batch, tasks))
    (HERE / "plan_goals.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in goals), "utf-8")
    (HERE / "shards.json").write_text(json.dumps({str(j): [a["pkg"] for a in s] for j, s in enumerate(sh)}), "utf-8")
    spent = round(teacher.budget.spent(), 5)
    if E("DRY") == "1":
        print(f"DRY: {len(goals)} goals ({len(curated_goals)} curated), left=${left:.2f}, budget/job=${job_budget:.3f}, spend ${spent}")
        return out(skip=0, matrix=json.dumps(list(range(JOBS))), job_budget=job_budget, run_id=run_id, reason="dry")
    from huggingface_hub import CommitOperationAdd
    try:
        api.create_commit(
            repo_id=RAW,
            repo_type="dataset",
            commit_message=f"plan {run_id}",
            operations=[
                CommitOperationAdd(path_in_repo=f"gh/{run_id}/plan/spend.json",
                                   path_or_fileobj=json.dumps({"spent_usd": spent}).encode()),
                CommitOperationAdd(path_in_repo="used_goals.txt",
                                   path_or_fileobj="\n".join(sorted(u for u in used if u)).encode()),
            ],
        )
    except Exception as ex:
        print(f"warning: HF commit skipped ({type(ex).__name__}: {str(ex)[:120]})")
    per = {j: sum(g["job"] == j for g in goals) for j in range(JOBS)}
    print(f"{len(usable)} usable apps, {len(goals)} goals ({len(curated_goals)} curated), per job min {min(per.values())} max {max(per.values())}, "
          f"left_before_reserve ${left:.2f} (reserve ${JUDGE_RESERVE:.2f}), job_budget ${job_budget:.3f}, plan spend ${spent:.3f}")
    out(skip=0 if goals else 1, matrix=json.dumps(list(range(JOBS))), job_budget=job_budget, run_id=run_id, reason="ok")


if __name__ == "__main__":
    main()
