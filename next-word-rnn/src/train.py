"""Matn faylidan keyingi so'z RNN modelini o'qitish."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.model import NextWordRNN
from src.text_utils import make_vocab, tokenize

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "matn.txt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--context", type=int, default=5, help="Kontekstdagi so'zlar soni")
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.context < 1 or args.epochs < 1:
        parser.error("--context va --epochs kamida 1 bo'lishi kerak")
    if not args.data.exists():
        parser.error(f"Matn fayli topilmadi: {args.data}")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokens = tokenize(args.data.read_text(encoding="utf-8"))
    if len(tokens) <= args.context:
        parser.error("Matnda kontekst yaratish uchun so'zlar yetarli emas")
    vocab = make_vocab(tokens)
    ids = [vocab.get(token, 0) for token in tokens]
    x = torch.tensor([ids[i - args.context:i] for i in range(args.context, len(ids))], dtype=torch.long)
    y = torch.tensor([ids[i] for i in range(args.context, len(ids))], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NextWordRNN(len(vocab), hidden_size=args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch_x)
        if (epoch + 1) % max(1, args.epochs // 10) == 0 or epoch == 0:
            print(f"Epoch {epoch + 1:>3}/{args.epochs} | loss={total / len(x):.4f}")

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "vocab": vocab,
                "context_size": args.context, "hidden_size": args.hidden_size,
                "embedding_dim": 64}, model_dir / "next_word_rnn.pth")
    (model_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model saqlandi: {model_dir / 'next_word_rnn.pth'}")
    print(f"Lug'at: {len(vocab)} ta token | Qurilma: {device}")


if __name__ == "__main__":
    main()
