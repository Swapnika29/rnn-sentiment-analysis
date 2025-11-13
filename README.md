# Comparative Analysis of RNN Architectures for Sentiment Classification

This repository implements the full assignment pipeline on the **IMDb 50k movie reviews** dataset and evaluates **RNN, LSTM, and Bidirectional LSTM** models under controlled variations.

## Repo Layout
```
.
├── data/
│   └── (put the Kaggle CSV here as `IMDB Dataset.csv` OR IMDb train/test folders)
├── src/
│   ├── preprocess.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── experiments.py
│   └── utils.py
│   └── generate_tables.py
├── results/
│   ├── metrics.csv
│   └── plots/
    ├── tables_*.tex             
    └── run_* folders/           
├── report.pdf
├── requirements.txt
└── README.md
```
## Setup
- Python 3.10+ recommended
- Install dependencies:
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

## Dataset
- Download the IMDb Dataset.csv from Kaggle and place it under data/.

- The dataset contains 50,000 labeled reviews (25k positive, 25k negative) already split 50/50 for training and testing.

- You can also use the official IMDb dataset folder structure (aclImdb/train/, aclImdb/test/) — the script auto-detects both formats.

## Preprocessing
Generates token IDs with a top-10,000 vocab, removes punctuation, lowercases, tokenizes (NLTK), and pads/truncates to sequence lengths of **25, 50, 100**.
```bash
python src/preprocess.py --data_root data --vocab_size 10000 --seq_lens 25 50 100
```
### Output:

- data/train_*.pt and data/test_*.pt for each sequence length

- data/vocab.pkl (word index mapping)

- data/stats.json (average review length, vocab size, etc.)

## Train (single run)
```bash
python src/train.py   --data_root data --results_root results   --architecture lstm --activation relu --optimizer adam   --seq_len 50 --batch_size 32 --hidden_size 64 --num_layers 2   --dropout 0.5 --embedding_dim 100 --epochs 5 --grad_clip 1.0
```
### Each run_* folder stores

Loss logs (loss_log.csv) – per-epoch training and validation losses,training and validation accuracies, training and validation F1, and training time per epoch

Checkpoint (best.pt) – model weights saved at the best validation F1

Results are automatically appended to results/metrics.csv

## Evaluate (recompute on saved test split)
```bash
python src/evaluate.py --data_root data --results_root results --seq_len 50
```

## Batch Experiments
The script runs controlled sweeps while holding other hyperparameters fixed:
```bash
python src/experiments.py --data_root data --results_root results
```
It appends rows to `results/metrics.csv` like:
```
model,activation,optimizer,seq_len,grad_clipping,accuracy,f1,epoch_time_s,epochs
RNN,ReLU,Adam,50,Yes,0.87,0.85,42.1,5
```
## Evaluation
To recompute final test metrics:
```bash
python src/evaluate.py --data_root data --results_root results
```

## Plots
To generate all plots:
- Accuracy/F1 vs. sequence length
- Training loss vs. epochs (best & worst models, by F1)
```bash
python src/utils.py --make_plots --results_root results
```
## Results Summary
After all runs, use:
```bash
python src/generate_tables.py --metrics results/metrics.csv --outdir results
```

## Reproducibility
We fix seeds (42) across NumPy, random, and Torch. Please report your hardware (CPU/GPU & RAM) in the final report.

## Expected Runtime
- CPU-only on a laptop: ~minutes per config (depends on hardware). Use `--epochs 3` for quick sanity checks, then scale.
- Output:
  - `results/metrics.csv`
  - `results/plots/*.png`
  - Per-run logs in `results/run_*` folders.
