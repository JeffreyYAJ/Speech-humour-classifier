import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

class CamfranglaisDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=50):
        self.labels = labels
        self.max_len = max_len
        self.sequences = [self._encode(t, vocab) for t in texts]

    def _encode(self, text, vocab):
        tokens = full_pipeline(text)
        ids = [vocab.get(t, 1) for t in tokens]  # 1 = <UNK>

        if len(ids) < self.max_len:
            ids += [0] * (self.max_len - len(ids))
        return torch.tensor(ids[:self.max_len], dtype=torch.long)

    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return self.sequences[i], self.labels[i]


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=64, hidden_dim=128, num_classes=3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,  # BiLSTM = mieux pour le contexte
            dropout=0.3
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        emb = self.embedding(x)                    # (batch, seq, embed)
        out, (h, _) = self.lstm(emb)               # BiLSTM
        # Concatener les états cachés des deux directions
        h = torch.cat([h[-2], h[-1]], dim=1)       # (batch, hidden*2)
        return self.classifier(h)


def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for texts, labels in loader:
        texts, labels = texts.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)
