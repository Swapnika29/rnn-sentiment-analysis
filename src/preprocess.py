
import argparse, os, re, json, random
from collections import Counter
import numpy as np
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize

from utils import set_seed, save_json

RE_PUNCT = re.compile(r"[^a-z0-9\s]")

def clean_text(t):
    t = t.lower()
    t = RE_PUNCT.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def load_kaggle_csv(path):
    df = pd.read_csv(path)
    df = df.rename(columns={col: col.lower() for col in df.columns})
    assert "review" in df.columns and "sentiment" in df.columns
    df["label"] = (df["sentiment"].str.lower() == "positive").astype(int)
    return df[["review","label"]]

def load_acl_folder(root):
    # expects root/train/pos, root/train/neg, root/test/pos, root/test/neg with .txt files
    import glob
    rows = []
    for split in ["train","test"]:
        for lab, sub in [(1,"pos"), (0,"neg")]:
            for fp in glob.glob(os.path.join(root, split, sub, "*.txt")):
                with open(fp, "r", encoding="utf-8") as f:
                    rows.append({"review": f.read(), "label": lab, "split": split})
    return pd.DataFrame(rows)

def build_vocab(tokenized_texts, vocab_size=10000, min_freq=1):
    counter = Counter()
    for toks in tokenized_texts:
        counter.update(toks)
    most_common = [w for w,_ in counter.most_common(vocab_size-1)]  # reserve 0 for PAD
    stoi = {"<pad>": 0}
    for i,w in enumerate(most_common, start=1):
        stoi[w] = i
    itos = {i:w for w,i in stoi.items()}
    return stoi, itos

def texts_to_ids(tokenized_texts, stoi, seq_len):
    X = np.zeros((len(tokenized_texts), seq_len), dtype=np.int64)
    for i, toks in enumerate(tokenized_texts):
        ids = [stoi.get(t, 0) for t in toks]
        ids = ids[:seq_len]
        if len(ids) < seq_len:
            ids = ids + [0]*(seq_len-len(ids))
        X[i] = np.array(ids)
    return X

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="data")
    ap.add_argument("--vocab_size", type=int, default=10000)
    ap.add_argument("--seq_lens", type=int, nargs="+", default=[25,50,100])
    args = ap.parse_args()

    set_seed(42)
    os.makedirs(args.data_root, exist_ok=True)

    # Load data (Kaggle CSV preferred)
    kaggle_csv = os.path.join(args.data_root, "IMDB Dataset.csv")
    acl_root = os.path.join(args.data_root, "aclImdb")

    if os.path.exists(kaggle_csv):
        df = load_kaggle_csv(kaggle_csv)
        # Stratified 50/50 split if no predefined
        from sklearn.model_selection import train_test_split
        train_df, test_df = train_test_split(df, test_size=0.5, random_state=42, stratify=df["label"])
    elif os.path.isdir(acl_root):
        df = load_acl_folder(acl_root)
        train_df = df[df["split"]=="train"][["review","label"]].reset_index(drop=True)
        test_df  = df[df["split"]=="test"][["review","label"]].reset_index(drop=True)
    else:
        raise SystemExit("Place Kaggle CSV as data/IMDB Dataset.csv or ACL IMDb under data/aclImdb/.")

    # Clean & tokenize
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)  # some envs require this
    train_df["clean"] = train_df["review"].map(clean_text)
    test_df["clean"]  = test_df["review"].map(clean_text)
    train_tokens = train_df["clean"].map(word_tokenize).tolist()
    test_tokens  = test_df["clean"].map(word_tokenize).tolist()

    # Build vocab on training only
    stoi, itos = build_vocab(train_tokens, vocab_size=args.vocab_size)
    save_json(stoi, os.path.join(args.data_root, "stoi.json"))
    save_json(itos, os.path.join(args.data_root, "itos.json"))

    # Save stats
    avg_len = np.mean([len(t) for t in train_tokens])
    stats = {
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "avg_review_len_train": float(avg_len),
        "vocab_size": int(len(stoi))
    }
    save_json(stats, os.path.join(args.data_root, "stats.json"))

    # Convert and save for each seq_len
    for L in args.seq_lens:
        X_train = texts_to_ids(train_tokens, stoi, seq_len=L)
        X_test  = texts_to_ids(test_tokens,  stoi, seq_len=L)
        y_train = train_df["label"].to_numpy().astype(np.int64)
        y_test  = test_df["label"].to_numpy().astype(np.int64)

        np.save(os.path.join(args.data_root, f"X_train_{L}.npy"), X_train)
        np.save(os.path.join(args.data_root, f"y_train_{L}.npy"), y_train)
        np.save(os.path.join(args.data_root, f"X_test_{L}.npy"),  X_test)
        np.save(os.path.join(args.data_root, f"y_test_{L}.npy"),  y_test)

    print("Preprocessing complete. Files saved under", args.data_root)

if __name__ == "__main__":
    main()
