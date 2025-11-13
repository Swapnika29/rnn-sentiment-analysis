
import argparse, os, time
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from utils import set_seed, batchify, save_json
from models import build_model

def get_optimizer(name, params, lr=1e-3):
    name = name.lower()
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr)
    raise ValueError(f"Unknown optimizer: {name}")

def run_epoch(model, crit, opt, X, y, batch_size, train=True, grad_clip=0.0, device="cpu"):
    model.train(train)
    losses = []
    all_preds, all_true = [], []
    start = time.time()
    for xb, yb in batchify(X, y, batch_size=batch_size, shuffle=train):
        xb, yb = xb.to(device), yb.to(device)
        if train:
            opt.zero_grad()
        with torch.set_grad_enabled(train):
            out = model(xb)
            loss = crit(out, yb)
            if train:
                loss.backward()
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                opt.step()
        losses.append(loss.item())
        preds = (out.detach().cpu().numpy() >= 0.5).astype(int)
        all_preds.extend(preds.tolist())
        all_true.extend(yb.detach().cpu().numpy().astype(int).tolist())
    dur = time.time() - start
    acc = accuracy_score(all_true, all_preds)
    f1  = f1_score(all_true, all_preds, average="macro")
    return np.mean(losses), acc, f1, dur

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--architecture", type=str, default="lstm", choices=["rnn","lstm","bilstm"])
    ap.add_argument("--activation", type=str, default="relu", choices=["relu","tanh","sigmoid"])
    ap.add_argument("--optimizer", type=str, default="adam", choices=["adam","sgd","rmsprop"])
    ap.add_argument("--seq_len", type=int, default=50, choices=[25,50,100])
    ap.add_argument("--embedding_dim", type=int, default=100)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--grad_clip", type=float, default=0.0, help="0 disables clipping")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.results_root, exist_ok=True)

    # Load arrays
    X_train = np.load(os.path.join(args.data_root, f"X_train_{args.seq_len}.npy"))
    y_train = np.load(os.path.join(args.data_root, f"y_train_{args.seq_len}.npy"))
    X_test  = np.load(os.path.join(args.data_root, f"X_test_{args.seq_len}.npy"))
    y_test  = np.load(os.path.join(args.data_root, f"y_test_{args.seq_len}.npy"))

    vocab_size = len(np.load(os.path.join(args.data_root, f"X_train_{args.seq_len}.npy"))[0])  # placeholder we will read stoi
    # better: read stoi.json
    import json
    with open(os.path.join(args.data_root, "stoi.json")) as f:
        stoi = json.load(f)
    vocab_size = len(stoi)

    model = build_model(args.architecture, vocab_size, args.embedding_dim, args.hidden_size,
                        args.num_layers, args.dropout, args.activation)
    device = torch.device(args.device if torch.cuda.is_available() or args.device=="cpu" else "cpu")
    model.to(device)

    crit = nn.BCELoss()
    opt  = get_optimizer(args.optimizer, model.parameters(), lr=args.lr)

    # per-run log dir
    tag = f"{args.architecture}_{args.activation}_{args.optimizer}_L{args.seq_len}_clip{args.grad_clip}"
    run_dir = os.path.join(args.results_root, f"run_{tag}")
    os.makedirs(run_dir, exist_ok=True)
    loss_log_path = os.path.join(run_dir, "loss_log.csv")
    with open(loss_log_path, "w") as f:
        f.write("epoch,train_loss,val_loss,train_acc,val_acc,train_f1,val_f1,epoch_time_s\n")

    # simple 90/10 split from train for val
    n = len(X_train)
    split = int(0.9*n)
    X_tr, y_tr = X_train[:split], y_train[:split]
    X_val, y_val = X_train[split:], y_train[split:]

    epoch_times = []
    best_val_f1, best_snapshot = -1, None

    for ep in range(1, args.epochs+1):
        tr_loss, tr_acc, tr_f1, tr_dur = run_epoch(model, crit, opt, X_tr, y_tr, args.batch_size, True, args.grad_clip, device)
        val_loss, val_acc, val_f1, _  = run_epoch(model, crit, opt, X_val, y_val, args.batch_size, False, 0.0, device)
        epoch_times.append(tr_dur)

        with open(loss_log_path, "a") as f:
            f.write(f"{ep},{tr_loss:.6f},{val_loss:.6f},{tr_acc:.4f},{val_acc:.4f},{tr_f1:.4f},{val_f1:.4f},{tr_dur:.2f}\n")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_snapshot = os.path.join(run_dir, "best.pt")
            torch.save(model.state_dict(), best_snapshot)

    # Evaluate on test with best snapshot
    if best_snapshot and os.path.exists(best_snapshot):
        model.load_state_dict(torch.load(best_snapshot, map_location=device))

    test_loss, test_acc, test_f1, _ = run_epoch(model, crit, opt, X_test, y_test, args.batch_size, False, 0.0, device)

    # Append to global metrics.csv
    metrics_path = os.path.join(args.results_root, "metrics.csv")
    header = not os.path.exists(metrics_path)
    with open(metrics_path, "a") as f:
        if header:
            f.write("model,activation,optimizer,seq_len,grad_clipping,accuracy,f1,epoch_time_s,epochs,loss_log\n")
        f.write(f"{args.architecture.upper()},{args.activation.capitalize()},{args.optimizer.upper()},{args.seq_len},"
                f"{'Yes' if args.grad_clip and args.grad_clip>0 else 'No'},"
                f"{test_acc:.4f},{test_f1:.4f},{np.mean(epoch_times):.2f},{args.epochs},{loss_log_path}\n")

    print(f"Test Acc: {test_acc:.4f}  Test F1: {test_f1:.4f}  Avg Epoch Time (s): {np.mean(epoch_times):.2f}")
    print(f"Logged to {metrics_path} and {loss_log_path}")

if __name__ == "__main__":
    main()
