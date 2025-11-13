
import torch
import torch.nn as nn

def get_activation(name: str):
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unknown activation: {name}")

class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_size=64, num_layers=2,
                 dropout=0.5, activation="relu"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.rnn = nn.RNN(input_size=embedding_dim, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True, nonlinearity="tanh", dropout=dropout if num_layers>1 else 0.0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
        self.out = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x)
        out, h = self.rnn(emb)   # out: (B, T, H); take last timestep
        last = out[:, -1, :]
        logits = self.fc(last)
        return self.out(logits).squeeze(1)

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim=100, hidden_size=64, num_layers=2,
                 dropout=0.5, activation="relu", bidirectional=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(input_size=embedding_dim, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout if num_layers>1 else 0.0,
                            bidirectional=bidirectional)
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(out_dim, hidden_size),
            get_activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
        self.out = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x)
        out, (h, c) = self.lstm(emb)
        last = out[:, -1, :]
        logits = self.fc(last)
        return self.out(logits).squeeze(1)

def build_model(arch, vocab_size, embedding_dim=100, hidden_size=64, num_layers=2, dropout=0.5, activation="relu"):
    arch = arch.lower()
    if arch == "rnn":
        return RNNClassifier(vocab_size, embedding_dim, hidden_size, num_layers, dropout, activation)
    elif arch == "lstm":
        return LSTMClassifier(vocab_size, embedding_dim, hidden_size, num_layers, dropout, activation, bidirectional=False)
    elif arch == "bilstm":
        return LSTMClassifier(vocab_size, embedding_dim, hidden_size, num_layers, dropout, activation, bidirectional=True)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
