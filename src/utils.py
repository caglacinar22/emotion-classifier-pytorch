import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text

def load_data(path):
    df = pd.read_csv(path)
    df["text"] = df["text"].astype(str).apply(clean_text)
    return df

class EmotionDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=50):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def encode(self, text):
        tokens = text.split()
        ids = [self.vocab.get(tok, self.vocab["<unk>"]) for tok in tokens]
        ids = ids[:self.max_len]
        ids += [0] * (self.max_len - len(ids))
        return torch.tensor(ids)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        x = self.encode(self.texts[idx])
        y = torch.tensor(self.labels[idx])
        return x, y

def build_vocab(texts, min_freq=2):
    freq = {}
    for text in texts:
        for tok in text.split():
            freq[tok] = freq.get(tok, 0) + 1

    vocab = {"<pad>": 0, "<unk>": 1}
    for word, count in freq.items():
        if count >= min_freq:
            vocab[word] = len(vocab)

    return vocab
