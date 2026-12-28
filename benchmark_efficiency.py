"""
benchmark_efficiency.py -- efficiency benchmark: every method measured the SAME way on ONE idle GPU, with its own training script and recipe.

For each method its real training script is run on a fixed small workload (breast, order 1, seed 0, EPOCHS
epochs per domain, no early stopping, no checkpoints) with timers around the method hooks, then the final model
is timed at inference. Measured:
  params_M, gflops             model size / compute per image (from the pipeline)
  trainable_M                  parameters with gradients while learning domain 2 (after begin_task)
  sec_per_epoch                median training epoch time (train pass + validation pass), per domain
  overhead_sec_per_domain      begin_task + post_train + end_task (e.g. DyWM Fisher + tau, DUCT merge /
                               retraining / transport, Mamba-CL covariances + SVD, GC2 stage 2), mean per domain
  end_task_sec_per_domain      end_task alone (Fisher / covariances), mean per domain
  peak_train_mem_MB            peak GPU memory during the whole sequence
  infer_ms_bs1                 latency of one image, domain-agnostic inference (method.forward_eval), all heads
  infer_img_per_s_bs64         throughput at batch 64;  peak_infer_mem_MB at batch 64
  real_epochs_breast_o1        median epochs actually run per domain in the finished breast order-1 runs (results/)
  est_breast_o1_min            estimated time of a REAL breast order-1 sequence on this GPU
                               = sum over domains of (real epochs x sec/epoch) + overhead
The benchmark run itself is deleted afterwards (results/<method>_bench, saved_models/<method>_bench).

The GPU must be idle (the script warns when other processes use it). Methods that live in another folder/env
(baselines) are benchmarked there with the same script; all JSONs go to results/efficiency/ and TABLE=1 merges
them (copy the JSONs of the other folder first).

  CUDA_VISIBLE_DEVICES=0 python benchmark_efficiency.py METHODS=vim_base-dywm,vim_base-finetune      # Vision Mamba env
  CUDA_VISIBLE_DEVICES=0 python benchmark_efficiency.py METHODS=vit_b16-duct,dinov2_b-uniprompt      # baseline env
  python benchmark_efficiency.py LIST=1          # the known methods
  python benchmark_efficiency.py TABLE=1         # results/efficiency/efficiency_table.csv (+ .md)
Options: EPOCHS=3 (per domain), CASE=breast, EXTRA="..." (added to every training command)
"""
import glob
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

# label -> (script, extra args, scale of post_train time to the real recipe or None)
ENTRIES = {
    # ---- Vision Mamba family (this repository, Vision Mamba environment)
    "vim_base-dywm":         ("train_dywm.py", "", None),
    "vim_base-dywm_notau":   ("train_dywm.py", "GAMMA=0", None),
    "vim_base-finetune":     ("train_finetune.py", "BACKBONE=vim_base RECIPE=max", None),
    "vim_base-ewc":          ("train_ewc.py", "BACKBONE=vim_base RECIPE=max", None),
    "vim_base-mambacl":      ("train_mambacl.py", "", None),
    # ---- baselines (baseline folder / environment)
    "resnet50-ewc":          ("train_ewc.py", "BACKBONE=resnet50", None),
    "resnet50-lwf":          ("train_lwf.py", "BACKBONE=resnet50", None),
    "resnet50-packnet":      ("train_packnet.py", "BACKBONE=resnet50", None),
    "resnet50-gc2":          ("train_gc2.py", "BACKBONE=resnet50 S2_EPOCHS={EPOCHS}", 250),   # stage 2: 250 epochs
    "dinov2_b-uniprompt":    ("train_uniprompt.py", "", None),
    "vit_b16-sprompts":      ("train_sprompts.py", "LR=0.003", None),
    "vit_b16-duct":          ("train_duct.py", "", None),
}
OUT_DIR = os.path.join("results", "efficiency")


def cli():
    cfg = {"METHODS": "", "EPOCHS": 3, "CASE": "breast", "EXTRA": "", "TABLE": 0, "LIST": 0, "_RUN": "",
           "_LABEL": ""}
    rest = []
    for tok in sys.argv[1:]:
        k, _, v = tok.partition("=")
        if k in cfg:
            cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], str) else v
        else:
            rest.append(tok)
    return cfg, rest


# ======================================================================= runner (inside the child process)
# Runs in a child process: patch common.run_sequence, then execute the method's own training script.
def runner(script, label, train_args):
    import torch
    import common as C

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    orig = C.run_sequence
    holder = {"begin": [], "post": [], "end": [], "trainable": []}

    # Wrap the method hooks with GPU-synchronised timers, run the normal sequence, then time inference.
    def patched(method, cfg):
        def wrap(name, key):
            f = getattr(method, name)

            def w(model, *a, **k):
                sync()
                t0 = time.time()
                r = f(model, *a, **k)
                sync()
                holder[key].append(time.time() - t0)
                holder["model"] = model
                if name == "begin_task":
                    holder["trainable"].append(sum(p.numel() for p in model.parameters() if p.requires_grad))
                return r
            setattr(method, name, w)
        for n, k in (("begin_task", "begin"), ("post_train", "post"), ("end_task", "end")):
            wrap(n, k)
        summary = orig(method, cfg)
        holder["summary_path"] = os.path.join(C.run_dirs(C._method_tag(method, cfg), cfg)[0], "summary.json")
        holder["method"], holder["backbone"] = method.name, cfg["BACKBONE"]
        holder["inference"] = bench_inference(method, holder["model"], C, torch, sync)
        return summary

    # Training scripts call C.run_sequence(...) by attribute, so the patch takes effect.
    C.run_sequence = patched
    sys.argv = [script] + train_args
    import runpy
    runpy.run_path(script, run_name="__main__")
    s = json.load(open(holder["summary_path"]))
    eff = s["efficiency"]
    per_task_sec = []
    for t in s["tasks"]:
        secs = [h["sec"] for h in t.get("history", []) if "sec" in h]
        per_task_sec.append(statistics.median(secs) if secs else None)
    out = {"label": label, "method": holder["method"], "backbone": holder["backbone"], "script": script,
           "args": train_args, "params_M": eff["params"] / 1e6, "gflops": eff.get("gflops"),
           "trainable_M": (holder["trainable"][1] if len(holder["trainable"]) > 1 else holder["trainable"][0]) / 1e6,
           "sec_per_epoch_per_domain": per_task_sec,
           "sec_per_epoch": statistics.median([x for x in per_task_sec if x is not None]),
           "begin_sec": holder["begin"], "post_sec": holder["post"], "end_sec": holder["end"],
           "peak_train_mem_MB": eff.get("peak_gpu_mem_mb"), **holder["inference"],
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "torch": torch.__version__, "summary_path": holder["summary_path"]}
    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(out, open(os.path.join(OUT_DIR, f"raw_{label}.json"), "w"), indent=1)
    print(f"[BENCH] raw measurements -> {OUT_DIR}/raw_{label}.json")


# Inference on random 224x224 input: latency at batch 1, throughput and peak memory at batch 64.
def bench_inference(method, model, C, torch, sync):
    model.eval()
    dev = C.DEVICE
    res = {}
    with torch.no_grad():
        for bs, reps in ((1, 50), (64, 10)):
            x = torch.randn(bs, 3, C.IMG_SIZE, C.IMG_SIZE, device=dev)
            for _ in range(5):
                method.forward_eval(model, x)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            sync()
            t0 = time.time()
            for _ in range(reps):
                method.forward_eval(model, x)
            sync()
            el = (time.time() - t0) / reps
            if bs == 1:
                res["infer_ms_bs1"] = 1000.0 * el
            else:
                res["infer_img_per_s_bs64"] = bs / el
                res["peak_infer_mem_MB"] = (torch.cuda.max_memory_allocated() / 2 ** 20
                                            if torch.cuda.is_available() else None)
    return res


# ======================================================================= parent
def gpu_busy():
    try:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        return q
    except Exception:
        return ""


def real_epochs(method, backbone, case):
    """median epochs actually run per domain in the finished case/order-1 runs of this method"""
    files = glob.glob(os.path.join("results", method, backbone, case, "o1", "s*", "summary.json"))
    per = {}
    for f in files:
        for i, t in enumerate(json.load(open(f))["tasks"]):
            per.setdefault(i, []).append(t.get("epochs_run"))
    if not per:
        return None
    return [statistics.median([e for e in per[i] if e is not None]) for i in sorted(per)]


def finalize(label, post_scale, epochs, case):
    raw = json.load(open(os.path.join(OUT_DIR, f"raw_{label}.json")))
    n = len(raw["end_sec"])
    post = list(raw["post_sec"])
    #
    if post_scale:                                   # e.g. GC2 stage 2 measured with EPOCHS, real 250 epochs
        post = [p * post_scale / epochs for p in post]
    over = [raw["begin_sec"][i] + post[i] + raw["end_sec"][i] for i in range(n)]
    rep = real_epochs(raw["method"], raw["backbone"], case)
    est = None
    if rep and len(rep) == len(raw["sec_per_epoch_per_domain"]):
        est = sum(rep[i] * raw["sec_per_epoch_per_domain"][i] + over[i] for i in range(n)) / 60.0
    row = {"label": label, "gpu": raw["gpu"], "params_M": round(raw["params_M"], 2),
           "trainable_M": round(raw["trainable_M"], 3),
           "gflops": None if raw["gflops"] is None else round(raw["gflops"], 2),
           "sec_per_epoch": round(raw["sec_per_epoch"], 1),
           "sec_per_epoch_per_domain": [round(x, 1) for x in raw["sec_per_epoch_per_domain"]],
           "overhead_sec_per_domain": round(sum(over) / n, 1),
           "end_task_sec_per_domain": round(sum(raw["end_sec"]) / n, 1),
           "post_train_scaled_to_real": bool(post_scale),
           "peak_train_mem_MB": None if raw["peak_train_mem_MB"] is None else round(raw["peak_train_mem_MB"]),
           "infer_ms_bs1": round(raw["infer_ms_bs1"], 2), "infer_img_per_s_bs64": round(raw["infer_img_per_s_bs64"], 1),
           "peak_infer_mem_MB": None if raw["peak_infer_mem_MB"] is None else round(raw["peak_infer_mem_MB"]),
           f"real_epochs_{case}_o1": rep, f"est_{case}_o1_min": None if est is None else round(est, 1),
           "bench_epochs": epochs}
    json.dump(row, open(os.path.join(OUT_DIR, f"{label}.json"), "w"), indent=1)
    return row


def table():
    import pandas as pd
    rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT_DIR, "*.json")))
            if not os.path.basename(f).startswith("raw_")]
    if not rows:
        raise SystemExit(f"no results in {OUT_DIR}")
    df = pd.DataFrame(rows)
    gpus = df["gpu"].unique().tolist()
    if len(gpus) > 1:
        print(f"[WARN] measured on different GPUs {gpus}: only compare rows of the same GPU")
    df.to_csv(os.path.join(OUT_DIR, "efficiency_table.csv"), index=False)
    cols = [c for c in ["label", "params_M", "trainable_M", "gflops", "sec_per_epoch", "overhead_sec_per_domain",
                        "peak_train_mem_MB", "infer_ms_bs1", "infer_img_per_s_bs64", "peak_infer_mem_MB"]
            if c in df] + [c for c in df.columns if c.startswith("est_")]
    md = df[cols].to_markdown(index=False) if hasattr(df, "to_markdown") else df[cols].to_string(index=False)
    open(os.path.join(OUT_DIR, "efficiency_table.md"), "w").write(md + "\n")
    print(df[cols].to_string(index=False))
    print(f"\nSaved {OUT_DIR}/efficiency_table.csv and .md")


def main():
    cfg, rest = cli()
    if cfg["_RUN"]:
        return runner(cfg["_RUN"], cfg["_LABEL"], rest)
    if cfg["LIST"]:
        for k, (s, a, _) in ENTRIES.items():
            print(f"{k:<22} {s:<20} {a}")
        return
    if cfg["TABLE"]:
        return table()
    labels = [x for x in cfg["METHODS"].split(",") if x]
    if not labels:
        raise SystemExit("METHODS=label1,label2 (see LIST=1)")
    busy = gpu_busy()
    if busy:
        print(f"[WARN] other processes are using the GPU(s):\n{busy}\n -> timings are only valid on an idle GPU")
    os.makedirs(OUT_DIR, exist_ok=True)
    E = int(cfg["EPOCHS"])
    for label in labels:
        if label not in ENTRIES:
            print(f"[SKIP] unknown method {label} (LIST=1)")
            continue
        script, args, post_scale = ENTRIES[label]
        if not os.path.exists(script):
            print(f"[SKIP] {label}: {script} not in this folder")
            continue
        # Fixed small workload for every method: one block, EPOCHS epochs per domain, no early stopping,
        # no checkpoints, no resume; TAG=bench keeps it apart from the real results.
        targs = (args.format(EPOCHS=E).split() +
                 [f"CASE={cfg['CASE']}", "ORDER=1", "SEED=0", f"EPOCHS={E}", "PATIENCE=100000", "SAVE_CKPT=0",
                  "SAVE_TASK_CKPT=0", "RESUME=0", "TAG=bench"] + cfg["EXTRA"].split())
        print(f"\n===== [BENCH] {label}: python {script} {' '.join(targs)}", flush=True)
        t0 = time.time()
        rc = subprocess.run([sys.executable, os.path.abspath(__file__), f"_RUN={script}", f"_LABEL={label}"]
                            + targs).returncode
        raw = os.path.join(OUT_DIR, f"raw_{label}.json")
        if rc != 0 or not os.path.exists(raw):
            print(f"[FAIL] {label} (exit {rc}); leftovers: results/*_bench, saved_models/*_bench")
            continue
        case = cfg["CASE"]
        row = finalize(label, post_scale, E, case)
        rawd = json.load(open(raw))
        bench_res = os.path.dirname(rawd["summary_path"])                 # results/<m>_bench/<bb>/<case>/o1/s0
        top = bench_res.split(os.sep)[:2]
        if len(top) == 2 and top[1].endswith("_bench"):
            # remove the temporary benchmark run
            shutil.rmtree(os.path.join(*top), ignore_errors=True)
            shutil.rmtree(os.path.join("saved_models", top[1]), ignore_errors=True)
        print(f"[BENCH] {label}: {row['sec_per_epoch']} s/epoch, overhead {row['overhead_sec_per_domain']} s/domain, "
              f"peak {row['peak_train_mem_MB']} MB, inference {row['infer_ms_bs1']} ms/img (bs 1), "
              f"est. real {case} o1 {row['est_' + case + '_o1_min']} min  "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    table()


if __name__ == "__main__":
    main()
