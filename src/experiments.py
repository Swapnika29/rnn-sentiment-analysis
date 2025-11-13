# src/experiments.py  -- FULL GRID (162 runs) + idempotent skipping

import argparse, os, csv, subprocess

def build_cmd(args, arch, act, opt, L, clip):
    return [
        "python", "src/train.py",
        "--data_root", args.data_root,
        "--results_root", args.results_root,
        "--architecture", arch,
        "--activation", act,
        "--optimizer", opt,
        "--seq_len", str(L),
        "--grad_clip", str(clip),
        "--epochs", str(args.epochs),
    ]

def tag_from_args(arch, act, opt, L, clip):
    return f"{arch}_{act}_{opt}_L{L}_clip{clip}"

def tag_from_cmd(cmd):
    d = {}
    for i in range(len(cmd)):
        if cmd[i].startswith("--") and i + 1 < len(cmd):
            d[cmd[i].lstrip("-")] = cmd[i + 1]
    return tag_from_args(d["architecture"], d["activation"], d["optimizer"], d["seq_len"], d["grad_clip"])

def read_existing_configs(results_root):
    existing = set()
    metrics_path = os.path.join(results_root, "metrics.csv")
    if os.path.exists(metrics_path):
        with open(metrics_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    arch = row["model"].lower()
                    act  = row["activation"].lower()
                    opt  = row["optimizer"].lower()
                    L    = str(row["seq_len"])
                    clip = "1.0" if str(row["grad_clipping"]).lower() in ["yes","true","1"] else "0"
                    existing.add(tag_from_args(arch, act, opt, L, clip))
                except Exception:
                    pass
    return existing

def has_run_dir(results_root, tag):
    run_dir = os.path.join(results_root, f"run_{tag}")
    loss_log = os.path.join(run_dir, "loss_log.csv")
    return os.path.exists(loss_log)

def run_if_needed(cmd, results_root, existing_tags):
    tag = tag_from_cmd(cmd)
    if tag in existing_tags or has_run_dir(results_root, tag):
        print(f"== Skipping (already present): {tag}")
        return False
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return True

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--epochs", type=int, default=5)  # you chose 5
    args = ap.parse_args()

    os.makedirs(args.results_root, exist_ok=True)
    existing = read_existing_configs(args.results_root)

    architectures = ["rnn", "lstm", "bilstm"]
    activations   = ["sigmoid", "relu", "tanh"]
    optimizers    = ["adam", "sgd", "rmsprop"]
    seq_lens      = ["25", "50", "100"]
    clips         = ["0", "1.0"]

    total, ran, skipped = 0, 0, 0
    for arch in architectures:
        for act in activations:
            for opt in optimizers:
                for L in seq_lens:
                    for clip in clips:
                        total += 1
                        cmd = build_cmd(args, arch, act, opt, L, clip)
                        did_run = run_if_needed(cmd, args.results_root, existing)
                        if did_run:
                            ran += 1
                        else:
                            skipped += 1

    print(f"\nGrid complete. Total combos: {total} | Ran: {ran} | Skipped: {skipped}")
    print("Metrics appended to", os.path.join(args.results_root, "metrics.csv"))

if __name__ == "__main__":
    main()
