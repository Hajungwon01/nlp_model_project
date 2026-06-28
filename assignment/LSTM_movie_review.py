# -*- coding: utf-8 -*-
import os
import re
import random
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.model_selection import train_test_split
from konlpy.tag import Okt
import pytorch_lightning as pl
from torchmetrics.classification import BinaryAccuracy
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from dataclasses import dataclass


# 1. 설정값 정의
@dataclass
class Config:
    data_path: str = "./data/ratings.txt"
    max_len: int = 50
    max_vocab_size: int = 30000
    min_freq: int = 2
    batch_size: int = 64
    embedding_dim: int = 128
    hidden_dim: int = 256
    dropout: float = 0.5
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    max_epochs: int = 10
    val_ratio: float = 0.2
    num_workers: int = 4
    seed: int = 42


# 2. 전처리 함수들
okt = Okt()


def clean_korean_text(text: str) -> str:
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^가-힣0-9!?.,' ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> List[str]:
    return okt.morphs(text, stem=True)


def build_vocab(samples, config) -> Dict[str, int]:
    counter = Counter()
    for text, _ in samples:
        counter.update(tokenize(clean_korean_text(text)))
    word_to_index = {"<pad>": 0, "<unk>": 1}
    for word, freq in counter.most_common(config.max_vocab_size):
        if freq >= config.min_freq:
            word_to_index[word] = len(word_to_index)
    return word_to_index


# 3. 데이터셋 클래스
class NaverReviewDataset(Dataset):
    def __init__(self, samples, word_to_index, max_len):
        self.samples = samples
        self.word_to_index = word_to_index
        self.max_len = max_len

    def __len__(self): return len(self.samples)

    def __getitem__(self, index):
        text, label = self.samples[index]
        # 훈련/테스트 상관없이 동일한 전처리 적용
        tokens = tokenize(clean_korean_text(text))
        token_ids = [self.word_to_index.get(t, 1) for t in tokens][:self.max_len]
        token_ids += [0] * (self.max_len - len(token_ids))
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label, dtype=torch.float)


# 4. 모델 정의 (BCEWithLogitsLoss 사용)
class LSTMClassifier(pl.LightningModule):
    def __init__(self, vocab_size, config):
        super().__init__()
        self.save_hyperparameters()
        self.embedding = nn.Embedding(vocab_size, config.embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(config.embedding_dim, config.hidden_dim, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.hidden_dim * 2, 1)
        self.loss_fn = nn.BCEWithLogitsLoss()
        self.acc = BinaryAccuracy()

    def forward(self, x):
        _, (hidden, _) = self.lstm(self.embedding(x))
        return self.classifier(self.dropout(torch.cat([hidden[-2], hidden[-1]], dim=1))).squeeze(1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        self.log("val_loss", self.loss_fn(logits, y), prog_bar=True)
        self.log("val_acc", self.acc(torch.sigmoid(logits), y), prog_bar=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        self.log("test_acc", self.acc(torch.sigmoid(logits), y), prog_bar=True)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.config.learning_rate,
                                weight_decay=self.hparams.config.weight_decay)


# 5. 실행부
def main():
    config = Config()
    pl.seed_everything(config.seed)

    # 데이터 로드
    df = pd.read_csv(config.data_path, sep='\t', encoding='utf-8').dropna()
    samples = [(str(row['document']).strip(), int(row['label'])) for _, row in df.iterrows() if
               str(row['document']).strip()]

    train_raw, test_raw = train_test_split(samples, test_size=0.2, random_state=config.seed)
    word_to_index = build_vocab(train_raw, config)

    train_ds = NaverReviewDataset(train_raw, word_to_index, config.max_len)
    test_ds = NaverReviewDataset(test_raw, word_to_index, config.max_len)

    val_size = int(len(train_ds) * config.val_ratio)
    train_ds, val_ds = random_split(train_ds, [len(train_ds) - val_size, val_size])

    # DataLoader 설정 (num_workers 적용)
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, num_workers=config.num_workers)
    test_loader = DataLoader(test_ds, batch_size=config.batch_size, num_workers=config.num_workers)

    model = LSTMClassifier(len(word_to_index), config)

    trainer = pl.Trainer(
        max_epochs=config.max_epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        callbacks=[
            ModelCheckpoint(monitor="val_loss", mode="min"),
            EarlyStopping(monitor="val_loss", patience=2, mode="min")
        ]
    )

    trainer.fit(model, train_loader, val_loader)
    trainer.test(model, test_loader)


if __name__ == "__main__":
    main()