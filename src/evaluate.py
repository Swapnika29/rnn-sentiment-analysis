
import argparse, os, numpy as np, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from models import build_model
from utils import set_seed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--architecture", type=str, default="lstm")
    ap.add_argument("--activation", type=str, default="relu")
    ap.add_argument("--seq_len", type=int, default=50)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--num_layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--embedding_dim", type=int, default=100)
    ap.add_argument("--weights", type=str, default=None, help="path to model .pt")
    args = ap.parse_args()

    set_seed(42)

    with open(os.path.join(args.data_root, "stoi.json")) as f:
        import json
        stoi = json.load(f)
    vocab_size = len(stoi)

    model = build_model(args.architecture, vocab_size, args.embedding_dim, args.hidden_size,
                        args.num_layers, args.dropout, args.activation)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))

    X_test = np.load(os.path.join(args.data_root, f"X_test_{args.seq_len}.npy"))
    y_test = np.load(os.path.join(args.data_root, f"y_test_{args.seq_len}.npy"))

    model.eval()
    preds = []
    import torch.nn.functional as F
    with torch.no_grad():
        for i in range(0, len(X_test), 64):
            xb = torch.LongTensor(X_test[i:i+64])
            out = model(xb)
            preds.extend((out.numpy() >= 0.5).astype(int).tolist())
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, average="macro")
    print(f"Test Acc: {acc:.4f}  F1: {f1:.4f}")

if __name__ == "__main__":
    main()
