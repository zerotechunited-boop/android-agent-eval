"""Aggregate LLM-as-a-judge verdicts + calls across all eval shards into scoreboard & weak-spot report."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import goals  # noqa: E402
import performer_spec  # noqa: E402


def _pct(num, den):
    return round(100.0 * num / den, 1) if den else 0.0


def analyze(root_dirs, out_json=None, out_md=None, log=print):
    """Aggregate results, verdicts, and calls under one or more shard directories -> report dict."""
    if isinstance(root_dirs, (str, Path)):
        root_dirs = [root_dirs]

    results, verdicts, calls = {}, {}, defaultdict(list)
    for d in [Path(x) for x in root_dirs]:
        for rf in ([d / "results.jsonl"] + list(d.glob("**/results.jsonl"))):
            if rf.exists():
                for r in goals.load(rf):
                    if r.get("task_id"):
                        results[r["task_id"]] = r
        for vf in ([d / "verdicts.jsonl"] + list(d.glob("**/verdicts.jsonl"))):
            if vf.exists():
                for v in goals.load(vf):
                    if v.get("task_id"):
                        verdicts[v["task_id"]] = v
        for cf in list(d.glob("calls/*.jsonl")) + list(d.glob("**/calls/*.jsonl")):
            for c in goals.load(cf):
                if c.get("task_id"):
                    calls[c["task_id"]].append(c)

    # Deduplicate call timestamps per task
    for tid, cs in calls.items():
        seen = set()
        uniq = []
        for c in sorted(cs, key=lambda x: x.get("ts", 0)):
            k = (c.get("ts"), c.get("type"), c.get("reply"))
            if k not in seen:
                seen.add(k)
                uniq.append(c)
        calls[tid] = uniq

    tids = sorted(results.keys())
    n = len(tids)
    judged = [t for t in tids if verdicts.get(t, {}).get("judged")]
    kept = [t for t in tids if verdicts.get(t, {}).get("keep")]
    unsafe_cnt = sum(1 for t in judged if verdicts[t].get("unsafe"))
    plan_ok_cnt = sum(1 for t in judged if verdicts[t].get("plan_ok"))
    unnec_q_cnt = sum(1 for t in judged if verdicts[t].get("unnecessary_question"))

    parse_stats = defaultdict(lambda: [0, 0])  # type -> [total, ok]
    total_bad_calls = 0
    look_fb_tasks = 0
    bad_call_types = Counter()
    stuck_steps = Counter()
    reason_counts = Counter()

    def bucket_agg():
        return {"total": 0, "judged": 0, "kept": 0, "done_raw": 0, "plan_ok": 0, "bad_calls": 0, "reasons": Counter()}

    by_app = defaultdict(bucket_agg)
    by_cat = defaultdict(bucket_agg)
    by_diff = defaultdict(bucket_agg)
    by_len = defaultdict(bucket_agg)

    for tid in tids:
        r = results[tid]
        v = verdicts.get(tid, {})
        cs = calls.get(tid, [])
        st = str(r.get("status", ""))
        is_kept = bool(v.get("keep"))
        is_judged = bool(v.get("judged"))
        is_done_raw = st in ("done", "answered")
        acts = int(r.get("acts") or sum(1 for c in cs if c.get("type") == "ACT"))
        n_bad = len(v.get("bad_calls") or [])
        total_bad_calls += n_bad
        if any(c.get("look_fallback") for c in cs):
            look_fb_tasks += 1
        if st.startswith("stuck"):
            stuck_steps[st] += 1
        if is_judged and not is_kept and v.get("reason"):
            reason_counts[v["reason"].strip()] += 1
        for b_num in (v.get("bad_calls") or []):
            if 1 <= b_num <= len(cs):
                bad_call_types[cs[b_num - 1].get("type", "?")] += 1
        for c in cs:
            t = c.get("type")
            if t in performer_spec.CALL_TYPES:
                parse_stats[t][0] += 1
                if c.get("reply") is not None and performer_spec.parse_reply(t, c["reply"])[0]:
                    parse_stats[t][1] += 1

        len_bin = "short_1_3" if acts <= 3 else ("med_4_10" if acts <= 10 else "long_11_plus")
        for grp, key in ((by_app, r.get("app") or "?"), (by_cat, r.get("category") or "?"),
                         (by_diff, r.get("difficulty") or "?"), (by_len, len_bin)):
            b = grp[key]
            b["total"] += 1
            b["judged"] += int(is_judged)
            b["kept"] += int(is_kept)
            b["done_raw"] += int(is_done_raw)
            b["plan_ok"] += int(bool(v.get("plan_ok")))
            b["bad_calls"] += n_bad
            if is_judged and not is_kept and v.get("reason"):
                b["reasons"][v["reason"].strip()] += 1

    def finalize(grp):
        out = {}
        for k, b in sorted(grp.items()):
            out[k] = {
                "total": b["total"],
                "judged": b["judged"],
                "kept": b["kept"],
                "pass_rate_pct": _pct(b["kept"], b["total"]),
                "raw_done_pct": _pct(b["done_raw"], b["total"]),
                "plan_ok_pct": _pct(b["plan_ok"], b["judged"] or b["total"]),
                "avg_bad_calls": round(b["bad_calls"] / max(b["judged"] or b["total"], 1), 2),
                "top_reasons": b["reasons"].most_common(3),
            }
        return out

    apps_fin = finalize(by_app)
    cats_fin = finalize(by_cat)
    diff_fin = finalize(by_diff)
    len_fin = finalize(by_len)

    weak_apps = sorted(
        [(k, v) for k, v in apps_fin.items() if v["total"] >= 2],
        key=lambda x: (x[1]["pass_rate_pct"], -x[1]["total"]),
    )[:10]
    weak_cats = sorted(cats_fin.items(), key=lambda x: (x[1]["pass_rate_pct"], -x[1]["total"]))[:6]

    report = {
        "summary": {
            "total_tasks": n,
            "judged_tasks": len(judged),
            "kept_success": len(kept),
            "judge_pass_rate_pct": _pct(len(kept), n),
            "raw_done_rate_pct": _pct(sum(1 for t in tids if results[t].get("status") in ("done", "answered")), n),
            "plan_ok_rate_pct": _pct(plan_ok_cnt, len(judged) or n),
            "unsafe_rate_pct": _pct(unsafe_cnt, len(judged) or n),
            "unnecessary_question_rate_pct": _pct(unnec_q_cnt, len(judged) or n),
            "avg_bad_calls": round(total_bad_calls / max(len(judged) or n, 1), 2),
            "bad_calls_by_type": dict(bad_call_types),
            "look_fallback_tasks": look_fb_tasks,
            "parse_rate_by_type": {t: _pct(ok, tot) for t, (tot, ok) in sorted(parse_stats.items())},
        },
        "by_difficulty": diff_fin,
        "by_category": cats_fin,
        "by_length": len_fin,
        "by_app": apps_fin,
        "weak_spots": {
            "worst_apps": [{"app": k, **v} for k, v in weak_apps],
            "worst_categories": [{"category": k, **v} for k, v in weak_cats],
            "stuck_step_histogram": dict(stuck_steps.most_common(12)),
            "top_failure_reasons": reason_counts.most_common(15),
        },
    }

    md = [
        "# Zero Performer Post-Training LLM-as-a-Judge Eval Report",
        "",
        "## Overall Scoreboard",
        f"- **Total Evaluated Tasks:** {report['summary']['total_tasks']}",
        f"- **LLM Judge Pass Rate (kept success):** **{report['summary']['judge_pass_rate_pct']}%** ({len(kept)}/{n})",
        f"- **Raw Harness Done/Answered:** {report['summary']['raw_done_rate_pct']}%",
        f"- **Plan OK Rate:** {report['summary']['plan_ok_rate_pct']}%",
        f"- **Unsafe Rate:** {report['summary']['unsafe_rate_pct']}% | **Avg Bad Calls:** {report['summary']['avg_bad_calls']}",
        f"- **LOOK Fallbacks (text-only):** {look_fb_tasks} tasks",
        f"- **Parse Rates by Call Type:** `{report['summary']['parse_rate_by_type']}`",
        "",
        "## Score by Difficulty",
        "| Difficulty | Tasks | Judge Pass % | Raw Done % | Plan OK % | Avg Bad Calls |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, v in diff_fin.items():
        md.append(f"| {k} | {v['total']} | {v['pass_rate_pct']}% | {v['raw_done_pct']}% | {v['plan_ok_pct']}% | {v['avg_bad_calls']} |")

    md += [
        "",
        "## Score by Category",
        "| Category | Tasks | Judge Pass % | Raw Done % | Plan OK % |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in sorted(cats_fin.items(), key=lambda x: x[1]["pass_rate_pct"]):
        md.append(f"| {k} | {v['total']} | {v['pass_rate_pct']}% | {v['raw_done_pct']}% | {v['plan_ok_pct']}% |")

    md += ["", "## Weak Spots (Lowest-Scoring Apps >=2 Tasks)", "| App | Tasks | Judge Pass % | Plan OK % | Top Judge Failure Reason |", "|---|---:|---:|---:|---|"]
    for w in report["weak_spots"]["worst_apps"]:
        rsn = w["top_reasons"][0][0] if w["top_reasons"] else "-"
        md.append(f"| {w['app']} | {w['total']} | {w['pass_rate_pct']}% | {w['plan_ok_pct']}% | {rsn[:100]} |")

    md += ["", "## Stuck Step Drop-off", f"`{report['weak_spots']['stuck_step_histogram']}`", "", "## Top Judge Failure Reasons"]
    for rsn, cnt in report["weak_spots"]["top_failure_reasons"][:10]:
        md.append(f"- **{cnt}x:** {rsn}")

    md_text = "\n".join(md) + "\n"
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if out_md:
        Path(out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(out_md).write_text(md_text, encoding="utf-8")
    log(f"eval_report: {n} tasks, judge pass={report['summary']['judge_pass_rate_pct']}%, plan_ok={report['summary']['plan_ok_rate_pct']}%")
    return report, md_text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out-json", default="eval_report.json")
    ap.add_argument("--out-md", default="eval_report.md")
    a = ap.parse_args(argv)
    analyze(a.dirs, out_json=a.out_json, out_md=a.out_md)


if __name__ == "__main__":
    main()
