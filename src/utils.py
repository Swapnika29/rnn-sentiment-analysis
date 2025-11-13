
import argparse, os, random, time, json, re
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd

SEED = 42

def set_seed(seed=SEED):
    import torch, random, numpy as np
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def batchify(X, y, batch_size=32, shuffle=True):
    idx = np.arange(len(X))
    if shuffle:
        np.random.shuffle(idx)
    for i in range(0, len(X), batch_size):
        j = idx[i:i+batch_size]
        x_b = torch.LongTensor(X[j])
        y_b = torch.FloatTensor(y[j])
        yield x_b, y_b

def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def load_json(path):
    with open(path) as f:
        return json.load(f)

def plot_acc_f1_vs_seq(metrics_csv, out_png):
    df = pd.read_csv(metrics_csv)
    agg = (df.groupby(["seq_len"], as_index=False)
             .agg(accuracy=("accuracy","mean"), f1=("f1","mean")))
    plt.figure()
    for col in ["accuracy","f1"]:
        plt.plot(agg["seq_len"], agg[col], marker="o", label=col.upper())
    plt.xlabel("Sequence Length")
    plt.ylabel("Score")
    plt.title("Accuracy/F1 vs. Sequence Length")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def plot_loss_curves(best_log, worst_log, out_png):
    plt.figure()
    for label, log_path in [("Best", best_log), ("Worst", worst_log)]:
        if not os.path.exists(log_path): 
            continue
        df = pd.read_csv(log_path)
        plt.plot(df["epoch"], df["train_loss"], marker="o", label=f"{label} Train Loss")
        plt.plot(df["epoch"], df["val_loss"], marker="x", label=f"{label} Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (BCE)")
    plt.title("Training Loss vs. Epochs")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make_plots", action="store_true")
    ap.add_argument("--results_root", type=str, default="results")
    args = ap.parse_args()

    if args.make_plots:
        metrics_csv = os.path.join(args.results_root, "metrics.csv")
        os.makedirs(os.path.join(args.results_root, "plots"), exist_ok=True)
        out1 = os.path.join(args.results_root, "plots", "acc_f1_vs_seq.png")
        if os.path.exists(metrics_csv):
            plot_acc_f1_vs_seq(metrics_csv, out1)

            # Choose best & worst logs by F1
            df = pd.read_csv(metrics_csv)
            if len(df):
                best = df.sort_values("f1", ascending=False).iloc[0]
                worst = df.sort_values("f1", ascending=True).iloc[0]
                plot_loss_curves(best.get("loss_log", ""), worst.get("loss_log", ""),
                                 os.path.join(args.results_root, "plots", "loss_curves_best_worst.png"))
        print("Plots (if data exists) saved under results/plots/")

if __name__ == "__main__":
    main()
