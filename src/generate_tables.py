
# generate_tables.py
# Usage:
#   python generate_tables.py --metrics results/metrics.csv --outdir results
# Produces LaTeX tables:
#   tables_best_per_arch.tex, tables_mean_by_activation.tex,
#   tables_mean_by_optimizer.tex, tables_mean_by_clip.tex

import argparse, os
import pandas as pd

def bool_clip(val):
    v = str(val).strip().lower()
    if v in ["yes", "true", "1"]:
        return "1.0"
    return "0"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=str, default="results/metrics.csv")
    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.metrics)
    # normalize columns
    df["model"] = df["model"].str.lower()
    df["activation"] = df["activation"].str.lower()
    df["optimizer"] = df["optimizer"].str.lower()
    df["seq_len"] = df["seq_len"].astype(int)
    if "grad_clipping" in df.columns:
        df["clip"] = df["grad_clipping"].map(bool_clip)
    else:
        df["clip"] = "0"

    # 1) Best per architecture (by F1)
    best = df.sort_values("f1", ascending=False).groupby("model", as_index=False).first()
    best = best[["model","activation","optimizer","seq_len","clip","accuracy","f1","epoch_time_s"]]
    best.columns = ["Architecture","Activation","Optimizer","SeqLen","Clip","Accuracy","F1","EpochTime(s)"]
    open(args.outdir + "/tables_best_per_arch.tex", "w", encoding="utf-8").write(
        best.to_latex(index=False, float_format="%.4f")
    )

    # 2) Mean by activation
    act = df.groupby("activation", as_index=False)[["accuracy","f1","epoch_time_s"]].mean().round(4)
    act.columns = ["Activation","Accuracy","F1","EpochTime(s)"]
    open(args.outdir + "/tables_mean_by_activation.tex", "w", encoding="utf-8").write(
        act.to_latex(index=False, float_format="%.4f")
    )

    # 3) Mean by optimizer
    opt = df.groupby("optimizer", as_index=False)[["accuracy","f1","epoch_time_s"]].mean().round(4)
    opt.columns = ["Optimizer","Accuracy","F1","EpochTime(s)"]
    open(args.outdir + "/tables_mean_by_optimizer.tex", "w", encoding="utf-8").write(
        opt.to_latex(index=False, float_format="%.4f")
    )

    # 4) Mean by gradient clipping
    clip = df.groupby("clip", as_index=False)[["accuracy","f1","epoch_time_s"]].mean().round(4)
    clip["clip"] = clip["clip"].replace({"0": "No Clip (0)", "1.0": "Clip (1.0)"})
    clip.columns = ["Clip","Accuracy","F1","EpochTime(s)"]
    open(args.outdir + "/tables_mean_by_clip.tex", "w", encoding="utf-8").write(
        clip.to_latex(index=False, float_format="%.4f")
    )

    print("Wrote LaTeX tables to", args.outdir)

if __name__ == "__main__":
    main()
