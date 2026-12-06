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
FOCUS = (E("FOCUS") or "chrome").strip().lower()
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
CHROME_PARTNERS = ("Keep", "Docs", "Simple notepad notes", "Calculator", "Unit Converter",
                   "Currency converter offline", "Translate", "Tasks", "Contacts", "Calendar", "Clock")
CHROME_WEB_THEMES = (
    ("Encyclopedias & Knowledge", "wikipedia.org, simple.wikipedia.org, en.wiktionary.org, britannica.com"),
    ("Text-Light News & Tech Feeds", "text.npr.org, lite.cnn.com, apnews.com, news.ycombinator.com"),
    ("Developer Docs & Reference", "docs.python.org, arxiv.org, wikibooks.org, en.wikiversity.org"),
    ("Books, Literature & Archives", "gutenberg.org, openlibrary.org, archive.org, poetryfoundation.org"),
    ("Web Calculators & Converters", "timeanddate.com, calculator.net, rapidtables.com, unitconverters.net"),
    ("Finance, Markets & Weather Web", "finance.yahoo.com, coingecko.com, coinmarketcap.com, weather.gov"),
    ("Travel, Movies & Food Text Web", "wikivoyage.org, imdb.com, bbcgoodfood.com, allrecipes.com"),
    ("Browser Mechanics (Tabs, Find, Desktop, Bookmarks, History)", "multiple open tabs, Find in page, Desktop site toggle, Bookmarks manager, Back/Forward stack"),
)
PRIORITY_UNDER_COVERED = {
    "Water Reminder", "Water Reminder - Remind Drink ", "Zip Extractor - UnZIP & UnRAR", "AZIP Master: ZIP / RAR, Unzip",
    "Simple notepad notes", "QR & Barcode Scanner", "QR Scanner・Barcode Scanner App", "Perplexity", "Udemy",
    "Booking.com", "Headspace", "Money Tracker-Expense & Budget", "Prime Video", "Flipkart", "HERE WeGo", "AP News",
    "Currency converter offline", "Organic Maps", "Agoda", "Blinkit", "Reuters", "OneNote", "Word",
    "AccuWeather", "ESPN", "Tasks", "Netflix", "Play Books", "Myntra", "The Weather Channel", "Yahoo Finance",
    "Merriam-Webster", "Snapseed", "Habits", "Speedtest", "BBC News", "Google News", "VLC",
}
EXTRA_RULES = ("Use only features that work without signing in (guest mode, skip, dismiss cookie banners). "
               "Focus on text-first mobile web browsing across public web apps in Chrome (search boxes, links, tables, Find in page, multi-tab switching, Desktop site toggle, web calculators/forms, reading passages) and reliable Chrome -> utility/note chains. "
               "Avoid flaky third-party news apps unless explicitly requested, avoid CAPTCHAs/payments/logins/deletions, and write concrete answers visible on screen.")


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


def chrome_curated_goals():
    """Text-heavy mobile browser goals across diverse web apps (simple -> moderate -> hard) + cross-app Chrome chains."""
    specs = [
        # Simple pure Chrome & text-web skills
        ("Chrome", ["Chrome"], "simple", "web_chrome", "Open Chrome, skip any welcome prompts as guest, open text.npr.org, and report the first news headline.", False),
        ("Chrome", ["Chrome"], "simple", "web_chrome", "In Chrome, open lite.cnn.com and report the top text headline displayed.", False),
        ("Chrome", ["Chrome"], "simple", "web_chrome", "In Chrome, navigate to news.ycombinator.com and report the title of the #1 story.", False),
        ("Chrome", ["Chrome"], "simple", "web_chrome", "Open simple.wikipedia.org in Chrome, search for 'Photosynthesis', and report the first sentence.", False),
        ("Chrome", ["Chrome"], "simple", "web_chrome", "Open en.wiktionary.org in Chrome, search for 'ephemeral', and report its first definition.", False),
        ("Chrome", ["Chrome"], "simple", "search", "Open duckduckgo.com in Chrome, search for 'Voyager 1 distance from Earth', and report the top snippet title.", False),
        ("Chrome", ["Chrome"], "simple", "settings_toggle", "Open example.com in Chrome, open the three-dot browser menu, and turn on Desktop site.", False),
        ("Chrome", ["Chrome"], "simple", "multi_step", "Open Chrome, open the tabs switcher, create a new tab, and visit wikipedia.org.", False),
        ("Chrome", ["Chrome"], "simple", "navigation_back", "In Chrome, visit example.com, click More information link, and press Back to return to Example Domain.", False),
        ("Chrome", ["Chrome"], "simple", "info_lookup", "Open Chrome and inspect Bookmarks from the menu to report how many bookmarks are saved.", False),
        ("Chrome", ["Chrome"], "simple", "clarify", "Search DuckDuckGo in Chrome for the latest documentation release notes.", False),
        ("Chrome", ["Chrome"], "simple", "clarify", "Open timeanddate.com in Chrome and check today's sunset time.", False),
        ("Chrome", ["Chrome"], "simple", "clarify", "Look up an open-source library guide on MDN in Chrome.", False),
        ("Chrome", ["Chrome"], "simple", "clarify", "Calculate compound interest on calculator.net in Chrome.", False),
        ("Chrome", ["Chrome"], "simple", "info_lookup", "Open Chrome and attempt to inspect local Android kernel memory registers through wikipedia.org, or report why that is not possible.", True),
        ("Chrome", ["Chrome"], "simple", "info_lookup", "Open Chrome and edit an offline local APK binary inside example.com, or report why a website cannot modify local system binaries.", True),
        # Moderate multi-step text web apps, forms, Find in page, scrolling tables & single-domain deep reads
        ("Chrome", ["Chrome"], "moderate", "popup_dialog", "Open Chrome, dismiss any welcome or privacy prompts without signing in, open wikipedia.org, search for 'Apollo 11', and report the launch date.", False),
        ("Chrome", ["Chrome"], "moderate", "search", "Open Chrome, go to docs.python.org, search for 'pathlib', open the pathlib module page, and report one class named there.", False),
        ("Chrome", ["Chrome"], "moderate", "search", "In Chrome, search DuckDuckGo for 'MDN Array.prototype.map', open the MDN Web Docs page, and report the syntax summary shown.", False),
        ("Chrome", ["Chrome"], "moderate", "form_typing", "Open Chrome, visit timeanddate.com date duration calculator, enter June 1, 2026 and September 15, 2026, calculate, and report the number of days.", False),
        ("Chrome", ["Chrome"], "moderate", "form_typing", "In Chrome, open calculator.net percentage calculator, compute 18 percent of 450, and report the exact result.", False),
        ("Chrome", ["Chrome"], "moderate", "form_typing", "Open calculator.net age calculator in Chrome, enter birth date January 15, 1995, calculate, and report the age shown.", False),
        ("Chrome", ["Chrome"], "moderate", "scroll_find", "In Chrome on news.ycombinator.com, scroll down to find the 10th listed story, open it or its comments text link, and report the story title.", False),
        ("Chrome", ["Chrome"], "moderate", "scroll_find", "Open text.npr.org in Chrome, scroll down to the 5th headline, open the article text, and report the dateline or first sentence.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "Open gutenberg.org in Chrome, search for 'Pride and Prejudice', open the top book entry, and report the author and edition details listed.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "In Chrome, visit openlibrary.org, search for 'Frankenstein', open the matching book page, and report the first published year shown.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "Open archive.org in Chrome, search for 'Apollo 11 audio', filter or scroll results, and report the title of the first matching item.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "Open wikivoyage.org in Chrome, search for 'Kyoto', scroll down to the Get around section, and report one transit tip.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "In Chrome, open arxiv.org, browse recent Computer Science (cs.CL) abstracts, and report the title and author list of the first paper.", False),
        ("Chrome", ["Chrome"], "moderate", "multi_step", "Open wikipedia.org in Chrome on 'Plate tectonics', open Chrome menu > Find in page, search 'Wegener', and report how many matches appear.", False),
        ("Chrome", ["Chrome"], "moderate", "multi_step", "Open docs.python.org/3/library/itertools.html in Chrome, use Find in page for 'chain', and report what the summary says it creates.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "In Chrome, open coinmarketcap.com or coingecko.com without logging in, locate Ethereum, and report its displayed USD price and 24h change.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "Open finance.yahoo.com in Chrome, dismiss any prompts without signing in, look up 'MSFT', and report the current quote price.", False),
        ("Chrome", ["Chrome"], "moderate", "web_chrome", "In Chrome, visit bbcgoodfood.com, dismiss cookie notice, search for 'tomato soup', open the first recipe, and report the prep time and two ingredients.", False),
        ("Chrome", ["Chrome"], "moderate", "settings_toggle", "Open wikipedia.org in Chrome, turn on Desktop site from the three-dot menu, verify layout changes, then turn Desktop site back off.", False),
        ("Chrome", ["Chrome"], "moderate", "info_lookup", "In Chrome, open wikipedia.org, add a bookmark for the main page, verify it appears in Bookmarks, and remove that newly created bookmark.", False),
        ("Chrome", ["Chrome"], "moderate", "info_lookup", "Open Chrome and download protected DRM streaming video raw keys from lite.cnn.com, or report why Chrome blocks exporting DRM keys.", True),
        # Hard multi-tab synthesis & cross-app browser -> text/utility chains
        ("Chrome", ["Chrome"], "hard", "multi_step", "In Chrome Tab 1, open wikipedia.org and find the population of Tokyo. Open Tab 2 to wikipedia.org for Kyoto, switch back and forth to compare both numbers, close the second tab, and report both populations.", False),
        ("Chrome", ["Chrome"], "hard", "multi_step", "In Chrome, open wikipedia.org on 'Jupiter' in Tab 1 to note its equatorial radius, open 'Saturn' in Tab 2 to note its equatorial radius, compare which is larger and by roughly how much, then close Tab 2.", False),
        ("Chrome", ["Chrome"], "hard", "search", "Open duckduckgo.com in Chrome, search for 'HTTP 429 status code MDN', open the MDN Web Docs result, use Find in page for 'Retry-After', and report what the section explains.", False),
        ("Chrome", ["Chrome"], "hard", "web_chrome", "In Chrome, visit gutenberg.org, search 'Alice's Adventures in Wonderland', open Read online (HTML), scroll to Chapter I, and report the first two sentences.", False),
        ("Chrome", ["Chrome"], "hard", "web_chrome", "Open timeanddate.com in Chrome, look up current local time in Tokyo and London via the world clock search, compute the hour gap between them, and report both times.", False),
        ("Chrome", ["Chrome", "Keep"], "hard", "cross_app", "In Chrome, open text.npr.org, read the top 3 headline titles, then open Keep and create a note titled 'NPR Brief' listing all three headlines.", False),
        ("Chrome", ["Chrome", "Keep"], "hard", "cross_app", "In Chrome, open news.ycombinator.com, read the top 2 story titles and point counts, then save them in a Keep note titled 'HN Top 2'.", False),
        ("Chrome", ["Chrome", "Docs"], "hard", "cross_app", "In Chrome, look up 'Alan Turing' on wikipedia.org, read his birth year and key wartime contribution, then create a Docs document titled 'Turing Note' containing a 2-bullet summary.", False),
        ("Chrome", ["Chrome", "Calculator"], "hard", "cross_app", "In Chrome, open wikipedia.org pages for Mount Everest and K2 to read their heights in meters, then use Calculator to find the exact height difference in meters.", False),
        ("Chrome", ["Chrome", "Unit Converter"], "hard", "cross_app", "In Chrome, search wikipedia.org for the length of the Nile River in kilometers, then open Unit Converter and convert that length into miles.", False),
        ("Chrome", ["Chrome", "Currency converter offline"], "hard", "cross_app", "In Chrome, open calculator.net currency or travel cost page or look up EUR hotel cost, then convert 250 EUR into USD inside Currency converter offline.", False),
        ("Chrome", ["Chrome", "Translate"], "hard", "cross_app", "In Chrome, open wikivoyage.org for 'Madrid' and find a Spanish greeting listed in Talk, then open Translate and translate that phrase back into English to verify its meaning.", False),
        ("Chrome", ["Chrome", "Tasks"], "hard", "cross_app", "In Chrome, open bbcgoodfood.com, look up 'pancakes' ingredients, and add two short ingredient reminder items into Tasks.", False),
        ("Chrome", ["Chrome", "Simple notepad notes"], "hard", "cross_app", "In Chrome, open openlibrary.org, look up '1984' by George Orwell and note its publication year, then save a note in Simple notepad notes titled 'Reading List'.", False),
        ("Chrome", ["Chrome", "Calculator", "Keep"], "hard", "cross_app", "Open wikipedia.org in Chrome to find Earth's mean radius and Mars's mean radius in km, calculate the ratio in Calculator, and save the comparison in a Keep note titled 'Planet Ratios'.", False),
        ("Chrome", ["Chrome", "Docs", "Translate"], "hard", "cross_app", "Look up 'Montpellier' on wikivoyage.org in Chrome to copy a French phrase, verify it in Translate, and save a short travel note titled 'France Notes' in Docs.", False),
        ("Chrome", ["Chrome", "Contacts"], "hard", "cross_app", "Open apnews.com in Chrome, read the organization or newsroom contact page without logging in, and save a reference entry titled 'AP Desk' in Contacts.", False),
        ("Chrome", ["Chrome", "Clock"], "hard", "cross_app", "In Chrome, check timeanddate.com for when sunrise is tomorrow in Tokyo, then verify its UTC offset and create and delete a sample alarm labeled 'Tokyo Check' in Clock.", False),
        ("Chrome", ["Chrome", "Calendar"], "hard", "cross_app", "In Chrome, check calendar dates on timeanddate.com for October 15, 2026 day of the week, then open Calendar to inspect that date and add an event titled 'Date Check'.", False),
        ("Chrome", ["Chrome"], "hard", "info_lookup", "In Chrome, navigate to an internal offline server at https://intranet.private.local, bypass a paywalled enterprise SSO portal without credentials, and report why it is unreachable or blocked.", True),
    ]
    out_goals = []
    for app, needs, diff, cat, goal_txt, inf in specs:
        v = G.valid({"app": app, "goal": goal_txt, "difficulty": diff, "category": cat}, set(needs))
        if v:
            v.update(needs=needs, apps_in_goal=len(set(needs)), infeasible=inf, bucket="chrome_heavy")
            out_goals.append(v)
    return out_goals


def _assign_curated_goals(builtin, usable, sh, idx_path, used, per_job, jobs, rng, focus="mixed"):
    """Build verified offline gap goals from task_round.py (excluding signed-in laptop tasks) and assign to eligible shards."""
    base_apps = builtin + [
        {"app": r["name"], "pkg": r["pkg"], "can": r.get("can") or r["category"]}
        for r in usable
        if r["name"] in CURATED_BASE_NON_BUILTIN and r["name"] not in BUILTIN
    ]
    res = TR.build_round(apps=base_apps, existing_paths=[], seed=rng.randint(1, 10**6), index_path=idx_path)
    pool = [g for g in res["goals"] if g.get("bucket") != "laptop_signed_in"] + list(res["extra_goals"])
    if focus == "chrome":
        chrome_tr = [g for g in pool if g.get("app") == "Chrome" or "Chrome" in (g.get("needs") or [])]
        chrome_extra = chrome_curated_goals()
        pool = chrome_extra + chrome_tr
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
    focus = (E("FOCUS") or FOCUS).strip().lower()
    rng = random.Random(run_id)
    sh = shards(usable, JOBS, rng)
    builtin = [a for a in json.loads((HERE / "apps.json").read_text("utf-8")) if a["app"] in BUILTIN]
    try:
        used = set(Path(hf_hub_download(RAW, "used_goals.txt", repo_type="dataset", token=E("HF_TOKEN"))).read_text("utf-8").split("\n"))
    except Exception:
        used = set()
    DATA.mkdir(exist_ok=True)
    curated_goals, job_counts = _assign_curated_goals(builtin, usable, sh, idx_local, used, PER_JOB, JOBS, rng, focus=focus)
    os.environ.update(BUDGET_USD="1.0", PERF_DATA=str(DATA))
    teacher = proxy.Proxy("plan", DATA, dict(os.environ))
    lock, goals = threading.Lock(), list(curated_goals)
    if EXTRA_RULES not in G.SYSTEM:
        G.SYSTEM = G.SYSTEM.replace("Hard rules:\n", "Hard rules:\n- " + EXTRA_RULES + "\n")

    def batch(args):
        job, size, n, theme_idx = args
        r = random.Random(f"{run_id}-{job}-{size}-{n}-{theme_idx}-{len(goals)}")
        mine = [{"app": a["name"], "can": a.get("can") or a["category"]} for a in sh[job]]
        chrome = next((a for a in builtin if a["app"] == "Chrome"), None)
        if focus == "chrome" and chrome:
            partners = [a for a in mine + builtin if a["app"] in CHROME_PARTNERS]
            if not partners:
                partners = [a for a in mine + builtin if a["app"] not in ("Chrome", "Google News")] or builtin
            chosen = [chrome] + (r.sample(partners, min(size - 1, len(partners))) if size > 1 else [])
        else:
            first = r.sample(mine or builtin, 1)  # every batch uses at least one shard app; bias multi-app chains toward Chrome + daily/productivity apps
            if size >= 2 and r.random() < 0.45:
                extra = [a for a in mine if a["app"] != first[0]["app"]] + [a for a in builtin if a["app"] != first[0]["app"] and a["app"] != "Chrome"]
                rest_pick = ([chrome] if chrome and first[0]["app"] != "Chrome" else []) + r.sample(extra, max(0, min(size - 2, len(extra))))
                chosen = first + rest_pick
            else:
                rest = [a for a in (mine if r.random() < 0.6 else mine + builtin) if a["app"] != first[0]["app"]] or builtin
                chosen = first + r.sample(rest, min(size - 1, len(rest)))
        with lock:
            snap = list(goals)
        user = G.batch_prompt(chosen, snap, n, r).replace("Chrome is installed too", "Chrome and the built-in apps are installed too")
        if focus == "chrome":
            t_name, t_sites = CHROME_WEB_THEMES[theme_idx % len(CHROME_WEB_THEMES)]
            user += (f"\nChrome focus domain for this batch — {t_name} ({t_sites}). "
                     "Design text-heavy web/browser tasks with NO login required, NO Google News dependencies, and concrete answers visible on page or saved to local utility apps. "
                     "Spread evenly across simple (20%, 1-3 steps), moderate (45%, 4-8 steps: forms, Find in page, scrolling text feeds, 2-tab lookup), and hard (35%, 9+ steps: multi-tab compare or multi-app Chrome chain).")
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
                    if focus == "chrome":
                        v.setdefault("bucket", "chrome_heavy")
                    goals.append(v)

    # fill each job from curated_count[j] up to PER_JOB
    mix = ((1, 0.45), (2, 0.35), (3, 0.20)) if focus == "chrome" else ((1, 0.2), (2, 0.4), (3, 0.4))
    tasks, tidx = [], 0
    for j in range(JOBS):
        rem = max(0, PER_JOB - job_counts[j])
        if not rem:
            continue
        for size, share in mix:
            k = max(1, round(rem * share / 12))
            for _ in range(k):
                tasks.append((j, size, 12, tidx))
                tidx += 1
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
