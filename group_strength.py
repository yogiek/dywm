"""
DyWM v2 -- group strengths from the forgetting attribution of ViM-FT on the VALIDATION split of the
tuning blocks (order 1, seed 0 of every case; the same blocks/splits Optuna uses). The test sets are never
used, so the RQ1 test-set analysis (results/rq1/) stays an independent confirmation.

Input : results/rq1_val/finetune/<case>_o1_s0.csv   (rq1_attribution.py ... SPLIT=val OUT=results/rq1_val)
For every group g (embed, in_proj, conv1d, x_proj, dt_proj, A_log, D, out_proj, norm):
  a_g    = macro-F1 recovered on the old domain(s) when g alone is put back            (mean over old domains)
  rnd_g  = the same for the size-matched random controls (mean over repetitions)
  r_g    = (a_g + S) / (rnd_g + S)      S = SMOOTH macro-F1 points (default 0.5): shrinks noisy small groups
           to 1; clipped to [1/CLIP, CLIP]
  r_g > 1  : g holds MORE forgetting than the same number of random parameters  -> protect more (e.g. conv1d)
  r_g < 1  : less than its size                                                   -> protect less (e.g. A_log)
"pooled" = mean of a_g and rnd_g over the cases (each case weighted equally), then the same formula.
train_dywm2.py uses  m_g = r_g ** BETA, renormalised so that the parameter-weighted mean of m is 1
(BETA = 0 -> DyWM v1 exactly).

  python group_strength.py                    # -> configs/group_strength.json + printed table
  python group_strength.py SMOOTH=1.0
"""
import os
import sys
import glob
import json

import pandas as pd

GROUPS = ["embed", "in_proj", "conv1d", "x_proj", "dt_proj", "A_log", "D", "out_proj", "norm"]


def cli():
    cfg = {"IN": os.path.join("results", "rq1_val", "finetune"), "OUT": os.path.join("configs", "group_strength.json"),
           "SMOOTH": 0.5, "CLIP": 10.0, "BLOCK": "o1_s0", "ALLOW_MISSING": 0}
    for tok in sys.argv[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip().upper()
            cfg[k] = type(cfg[k])(v) if k in cfg else v
    return cfg


def ratio(a, r, s, c):
    num, den = max(a + s, 0.1 * s), max(r + s, 0.1 * s)
    return float(min(max(num / den, 1.0 / c), c))


def main():
    cfg = cli()
    files = sorted(glob.glob(os.path.join(cfg["IN"], f"*_{cfg['BLOCK']}.csv")))
    if not files:
        raise SystemExit(f"No {cfg['BLOCK']} block CSVs in {cfg['IN']}. Run first, for every case:\n"
                         f"  python rq1_attribution.py METHOD=finetune CASE=<case> ORDER=1 SEED=0 SPLIT=val "
                         f"OUT=results/rq1_val")
    per_case, raw = {}, {}
    for f in files:
        meta_p = f[:-4] + "_meta.json"
        meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
        if meta.get("split") != "val":
            raise SystemExit(f"{f}: split = {meta.get('split')!r}. DyWM v2 must be built from the VALIDATION "
                             f"split (SPLIT=val), never from the test split.")
        if not meta.get("n_random"):
            raise SystemExit(f"{f}: no random controls (N_RANDOM=0). Re-run with N_RANDOM=5.")
        df = pd.read_csv(f)
        case = df["case"].iloc[0]
        g_rows = df[df["kind"] == "group"]
        r_rows = df[df["kind"] == "random"]
        a = g_rows.groupby("label")["recovery_f1"].mean()            # mean over old domains
        r = r_rows.groupby("target")["recovery_f1"].mean()            # mean over old domains and repetitions
        forg = g_rows.groupby("old_idx")["forgetting_f1"].first().mean()
        raw[case] = {"a": {g: float(a.get(g, 0.0)) for g in GROUPS}, "rnd": {g: float(r.get(g, 0.0)) for g in GROUPS},
                     "forgetting_f1": float(forg), "block": os.path.basename(f)[:-4]}
        per_case[case] = {g: ratio(raw[case]["a"][g], raw[case]["rnd"][g], cfg["SMOOTH"], cfg["CLIP"]) for g in GROUPS}
    cases = sorted(raw)
    expected = ["blood", "breast", "skin"]
    missing = [c for c in expected if c not in raw]
    if missing and not int(cfg["ALLOW_MISSING"]):
        raise SystemExit(f"No validation attribution for {missing} (finetune task checkpoints of order 1, seed 0 "
                         f"missing?). Fix it, or pass ALLOW_MISSING=1 to build the strengths without them.")
    pa = {g: sum(raw[c]["a"][g] for c in cases) / len(cases) for g in GROUPS}
    pr = {g: sum(raw[c]["rnd"][g] for c in cases) / len(cases) for g in GROUPS}
    pooled = {g: ratio(pa[g], pr[g], cfg["SMOOTH"], cfg["CLIP"]) for g in GROUPS}

    print(f"Group strength r_g from ViM-FT validation attribution ({', '.join(raw[c]['block'] for c in cases)}),"
          f" SMOOTH={cfg['SMOOTH']}, CLIP={cfg['CLIP']}")
    print("Forgetting (val macro-F1 pts): " + ", ".join(f"{c} {raw[c]['forgetting_f1']:.2f}" for c in cases))
    hdr = f"{'group':<9}" + "".join(f"{c:>17}" for c in cases) + f"{'pooled':>17}"
    print(hdr + "\n" + " " * 9 + "".join(f"{'a / rnd -> r':>17}" for _ in cases + ['p']))
    for g in GROUPS:
        line = f"{g:<9}"
        for c in cases:
            line += f"  {raw[c]['a'][g]:5.2f}/{raw[c]['rnd'][g]:5.2f}->{per_case[c][g]:4.2f}"
        line += f"  {pa[g]:5.2f}/{pr[g]:5.2f}->{pooled[g]:4.2f}"
        print(line)
    small = [c for c in cases if raw[c]["forgetting_f1"] < 1.0]
    if small:
        print(f"[NOTE] validation forgetting < 1 F1 point in {small}: their ratios are close to 1 by the "
              f"smoothing (little information) -> prefer GS_SOURCE=pooled")
    os.makedirs(os.path.dirname(cfg["OUT"]) or ".", exist_ok=True)
    out = {"pooled": pooled, **per_case,
           "meta": {"source": "rq1_attribution.py METHOD=finetune SPLIT=val, blocks " +
                    ", ".join(raw[c]["block"] for c in cases),
                    "formula": "r_g = (a_g + S) / (rnd_g + S), clipped [1/CLIP, CLIP]",
                    "SMOOTH": cfg["SMOOTH"], "CLIP": cfg["CLIP"], "raw": raw}}
    json.dump(out, open(cfg["OUT"], "w"), indent=1)
    print(f"Saved {cfg['OUT']}")


if __name__ == "__main__":
    main()
