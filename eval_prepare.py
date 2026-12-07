"""Prepare job for post-training automated GitHub Actions evaluation (eval.yml).

Supports:
  1. Auto-watching a Kaggle SFT kernel (AUTO_EVAL_AFTER_KAGGLE=1 on schedule): waits until the latest
     Kaggle run completes and hasn't been evaluated yet in HF evals/kaggle_v<ver>.done.
  2. Manual dispatch with HF_MODEL or KAGGLE_KERNEL.
Downloads the merged/text-only checkpoint, ensures Qwen3_5ForCausalLM text-only format, downloads
prebuilt llama.cpp Ubuntu x64 binaries, converts + quantizes to Q4_K_M GGUF (~480 MB), selects balanced
benchmark goals (eval_goals.jsonl + shards), and writes GitHub outputs (skip, matrix, eval_id, apps_per_job).
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan  # noqa: E402
import task_round as TR  # noqa: E402

E = os.environ.get
RAW_REPO = f"{E('HF_USERNAME')}/zero-performer-raw"
SFT_DATA_REPO = f"{E('HF_USERNAME')}/zero-performer-sft-data"
APKS_REPO = f"{E('HF_USERNAME')}/zero-performer-apks"
GGUF_REPO = f"{E('HF_USERNAME')}/zero-performer-gguf"


def out(**kv):
    with open(E("GITHUB_OUTPUT") or os.devnull, "a", encoding="utf-8") as f:
        for k, v in kv.items():
            f.write(f"{k}={v}\n")
    print(" ".join(f"{k}={v}" for k, v in kv.items() if k != "matrix"), flush=True)


def run(cmd, cwd=None, check=True):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd)
    if check and r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}")
    return r.returncode


def check_kaggle_ready(api, kernel_slug):
    """-> (ready_bool, version_tag_or_reason)."""
    kuser, kkey = E("KAGGLE_USERNAME"), E("KAGGLE_KEY")
    if not kuser or not kkey:
        return False, "missing_kaggle_credentials"
    env = {**os.environ, "KAGGLE_USERNAME": kuser, "KAGGLE_KEY": kkey, "KAGGLE_API_TOKEN": kkey}
    r = subprocess.run(["kaggle", "kernels", "status", kernel_slug], env=env, capture_output=True, text=True)
    txt = (r.stdout + "\n" + r.stderr).strip()
    print("kaggle status:", txt, flush=True)
    if r.returncode != 0 or "Traceback" in txt or "ModuleNotFoundError" in txt:
        raise RuntimeError(f"kaggle status command error (rc={r.returncode}): {txt[-400:]}")
    if "COMPLETE" not in txt.upper():
        return False, "kaggle_not_complete"
    # Hash/stamp status output to track unique completed runs
    ver_m = re.search(r"status\s+[\"']?.*complete", txt, re.I)
    # Also fetch kernel history/version via metadata/output listing or HF marker
    r2 = subprocess.run(["kaggle", "kernels", "list", "--mine", "--search", kernel_slug.split("/")[-1], "--csv"],
                        env=env, capture_output=True, text=True)
    stamp = (r2.stdout.strip().splitlines()[-1] if r2.stdout.strip() else txt)[:80]
    import hashlib
    tag = "kg_" + hashlib.sha1(stamp.encode()).hexdigest()[:10]
    marker = f"evals/{tag}.done"
    try:
        if api.file_exists(RAW_REPO, marker, repo_type="dataset") and E("FORCE") != "1":
            return False, f"already_evaluated_{tag}"
    except Exception:
        pass
    return True, tag


def ensure_text_only(model_dir):
    """If model_dir is multimodal Qwen3.5 (text_config / model.language_model.*), strip to Qwen3_5ForCausalLM."""
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text("utf-8"))
    if "text_config" not in cfg:
        return model_dir
    from safetensors import safe_open
    from safetensors.torch import save_file

    dst = model_dir.parent / (model_dir.name + "_text")
    dst.mkdir(parents=True, exist_ok=True)
    text_tensors = {}
    for sf in sorted(model_dir.glob("model*.safetensors")):
        with safe_open(sf, "pt") as s:
            for k in s.keys():
                if k.startswith("model.language_model."):
                    text_tensors["model." + k[len("model.language_model."):]] = s.get_tensor(k).contiguous()
                elif not k.startswith("mtp.") and "visual" not in k:
                    text_tensors[k] = s.get_tensor(k).contiguous()
    out_cfg = dict(cfg["text_config"])
    out_cfg.update({
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "tie_word_embeddings": True,
        "mtp_num_hidden_layers": 0,
        "transformers_version": cfg.get("transformers_version", ""),
    })
    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    save_file(text_tensors, str(dst / "model.safetensors"), metadata={"format": "pt"})
    for fn in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"):
        if (model_dir / fn).exists():
            shutil.copy2(model_dir / fn, dst / fn)
    print(f"Converted checkpoint to text-only Qwen3_5ForCausalLM ({len(text_tensors)} tensors) -> {dst}", flush=True)
    return dst


def fetch_llama_bin(bin_dir):
    """Download prebuilt ggml-org/llama.cpp Linux x64 binaries (llama-server + llama-quantize)."""
    bin_dir = Path(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    headers = {"Accept": "application/vnd.github+json"}
    if E("GH_API_TOKEN"):
        headers["Authorization"] = f"Bearer {E('GH_API_TOKEN')}"
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", headers=headers)
    rels = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    asset = None
    for rel in rels:
        asset = next(
            (
                a for a in rel.get("assets", [])
                if "-bin-ubuntu-x64" in a["name"]
                and not a["name"].endswith((".sha256", ".sig"))
                and not a["name"].startswith("cudart-")
            ),
            None,
        )
        if asset:
            break
    if not asset:
        raise RuntimeError("No bin-ubuntu-x64 asset found in recent llama.cpp releases")
    arc = bin_dir / asset["name"]
    print("Downloading llama.cpp binary:", asset["name"], flush=True)
    urllib.request.urlretrieve(asset["browser_download_url"], arc)
    if asset["name"].endswith(".zip"):
        run(f"unzip -q -o {arc} -d {bin_dir}")
    else:
        run(f"tar -xf {arc} -C {bin_dir}")
    arc.unlink(missing_ok=True)
    # Flatten binaries if nested inside build/bin/
    for name in ("llama-server", "llama-quantize"):
        found = list(bin_dir.rglob(name))
        if found and not (bin_dir / name).exists():
            shutil.copy2(found[0], bin_dir / name)
            os.chmod(bin_dir / name, 0o755)
        for so in bin_dir.rglob("*.so*"):
            dst_so = bin_dir / so.name
            if so != dst_so and not dst_so.exists():
                shutil.copy2(so, dst_so)


def build_eval_goals_and_shards(api, jobs, tasks_per_job, eval_id):
    """Load held-out eval_goals from HF or synthesize balanced benchmark goals, then shard across jobs."""
    from huggingface_hub import hf_hub_download

    try:
        idx_local = hf_hub_download(APKS_REPO, "index.json", repo_type="dataset", token=E("HF_TOKEN"))
        index = json.loads(Path(idx_local).read_text("utf-8"))
    except Exception:
        idx_local, index = None, []
    usable = [a for a in index if a.get("ok") and a.get("usable_without_login")]
    rng = random.Random(eval_id)
    sh = plan.shards(usable, jobs, rng)

    pool = []
    try:
        p = hf_hub_download(SFT_DATA_REPO, "eval_goals.jsonl", repo_type="dataset", token=E("HF_TOKEN"))
        pool = [json.loads(l) for l in Path(p).read_text("utf-8").splitlines() if l.strip()]
        print(f"Loaded {len(pool)} held-out eval_goals from {SFT_DATA_REPO}", flush=True)
    except Exception:
        pass

    # Augment with Chrome-heavy + curated cross-app benchmark tasks so every shard has rich coverage
    builtin = [a for a in json.loads((HERE / "apps.json").read_text("utf-8")) if a["app"] in plan.BUILTIN]
    base_apps = builtin + [
        {"app": r["name"], "pkg": r["pkg"], "can": r.get("can") or r["category"]}
        for r in usable
        if r["name"] in plan.CURATED_BASE_NON_BUILTIN and r["name"] not in plan.BUILTIN
    ]
    res = TR.build_round(apps=base_apps, existing_paths=[], seed=rng.randint(1, 10**6), index_path=idx_local)
    curated = plan.chrome_curated_goals() + [
        g for g in (res["goals"] + res["extra_goals"]) if g.get("bucket") != "laptop_signed_in" and "{TEST_EMAIL}" not in g.get("goal", "")
    ]

    seen_ids = set()
    merged = []
    for g in pool + curated:
        gid = g.get("id") or ""
        if gid and gid not in seen_ids and "{TEST_EMAIL}" not in g.get("goal", ""):
            seen_ids.add(gid)
            merged.append(g)
    rng.shuffle(merged)

    job_apps = [plan.BUILTIN | {a["name"] for a in s} for s in sh]
    assigned, counts = [], [0] * jobs
    for g in merged:
        req = set(g.get("needs") or []) | {g.get("app", "Chrome")}
        elig = [j for j in range(jobs) if counts[j] < tasks_per_job and req <= job_apps[j]]
        if not elig:
            continue
        j = min(elig, key=lambda x: (counts[x], rng.random()))
        row = dict(g)
        row["job"] = j
        row["needs"] = sorted(req)
        assigned.append(row)
        counts[j] += 1
        if all(c >= tasks_per_job for c in counts):
            break

    (HERE / "eval_goals.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in assigned), "utf-8")
    (HERE / "eval_shards.json").write_text(json.dumps({str(j): [a["pkg"] for a in s] for j, s in enumerate(sh)}), "utf-8")
    print(f"Prepared {len(assigned)} eval tasks across {jobs} jobs (min={min(counts)}, max={max(counts)})", flush=True)
    return len(assigned)


def convert_to_gguf(llama_src, text_dir, gguf_f16, no_mtp_flag, work_dir):
    """Run convert_hf_to_gguf.py inside an isolated venv so transformers never mutates sys.executable's huggingface_hub."""
    llama_src = Path(llama_src)
    venv_dir = Path(work_dir) / "llama_venv"
    run(f'"{sys.executable}" -m venv --system-site-packages "{venv_dir}"')
    vpy = venv_dir / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    try:
        run(f'"{vpy}" -m pip install -q "{llama_src / "gguf-py"}" protobuf sentencepiece safetensors transformers')
        run(f'"{vpy}" "{llama_src / "convert_hf_to_gguf.py"}" "{text_dir}" --outfile "{gguf_f16}" --outtype f16{no_mtp_flag}')
    finally:
        shutil.rmtree(venv_dir, ignore_errors=True)


def main():
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=E("HF_TOKEN"))
    jobs = int(E("JOBS") or "20")
    tasks_per_job = int(E("TASKS_PER_JOB") or "12")
    eval_id = E("EVAL_ID") or f"e{time.strftime('%m%d_%H%M', time.gmtime())}"
    hf_model = (E("HF_MODEL") or "").strip()
    kaggle_kernel = (E("KAGGLE_KERNEL") or "mustafabb/zero-performer-sft").strip()
    quant = (E("QUANT") or "Q4_K_M").strip()

    if E("EVENT_NAME") == "schedule" and E("AUTO_EVAL_AFTER_KAGGLE") != "1":
        return out(skip=1, eval_id=eval_id, matrix="[]", kaggle_tag="", reason="auto_watcher_disabled")

    kaggle_tag = ""
    if not hf_model:
        ready, info = check_kaggle_ready(api, kaggle_kernel)
        if not ready:
            return out(skip=1, eval_id=eval_id, matrix="[]", kaggle_tag="", reason=info)
        kaggle_tag = info

    bundle = HERE / "eval_bundle"
    bundle.mkdir(parents=True, exist_ok=True)
    raw_dir = bundle / "hf_model"
    if hf_model:
        print(f"Downloading HF model {hf_model} ...", flush=True)
        snapshot_download(hf_model, local_dir=str(raw_dir), token=E("HF_TOKEN"))
    else:
        kg_out = bundle / "kg_out"
        kg_out.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "KAGGLE_USERNAME": E("KAGGLE_USERNAME", ""), "KAGGLE_KEY": E("KAGGLE_KEY", ""),
               "KAGGLE_API_TOKEN": E("KAGGLE_KEY", "")}
        subprocess.run(["kaggle", "kernels", "output", kaggle_kernel, "-p", str(kg_out)], env=env, check=True)
        cand = next((p for p in (kg_out / "zero_performer_text", kg_out / "zero_performer_merged") if p.exists()), None)
        if cand is None:
            hits = list(kg_out.glob("**/config.json"))
            cand = hits[0].parent if hits else None
        if cand is None:
            raise RuntimeError("No merged model directory found in Kaggle kernel output")
        raw_dir = cand

    text_dir = ensure_text_only(raw_dir)
    gguf_f16 = bundle / "model-f16.gguf"
    gguf_q = bundle / "model.gguf"
    llama_src = bundle / "llama_src"
    fetch_llama_bin(bundle / "bin")
    run(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp.git {llama_src}")
    cfg_txt = json.loads((Path(text_dir) / "config.json").read_text("utf-8"))
    no_mtp_flag = " --no-mtp" if cfg_txt.get("mtp_num_hidden_layers") == 0 else ""
    convert_to_gguf(llama_src, text_dir, gguf_f16, no_mtp_flag, bundle)
    run(f"LD_LIBRARY_PATH={bundle / 'bin'}:${{LD_LIBRARY_PATH:-}} {bundle / 'bin' / 'llama-quantize'} {gguf_f16} {gguf_q} {quant}")
    gguf_f16.unlink(missing_ok=True)
    shutil.rmtree(llama_src, ignore_errors=True)
    if raw_dir.exists() and raw_dir != text_dir:
        shutil.rmtree(raw_dir, ignore_errors=True)
    if (bundle / "kg_out").exists():
        shutil.rmtree(bundle / "kg_out", ignore_errors=True)

    # Mirror quantized GGUF + eval metadata to HF for reproducibility
    try:
        api.create_repo(GGUF_REPO, repo_type="model", private=True, exist_ok=True)
        dst_name = f"zero-performer-{eval_id}-{quant}.gguf"
        api.upload_file(path_or_fileobj=str(gguf_q), path_in_repo=dst_name,
                        repo_id=GGUF_REPO, repo_type="model", commit_message=f"Upload GGUF {eval_id}")
        print(f"Uploaded GGUF to {GGUF_REPO}/{dst_name}", flush=True)
    except Exception as ex:
        print(f"warning: HF GGUF upload skipped: {ex}", flush=True)

    build_eval_goals_and_shards(api, jobs, tasks_per_job, eval_id)
    out(skip=0, eval_id=eval_id, matrix=json.dumps(list(range(jobs))), kaggle_tag=kaggle_tag, reason="ok")


if __name__ == "__main__":
    main()
