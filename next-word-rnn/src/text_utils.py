"""Matnni so'zlarga ajratish va lug'at yaratish."""

import re
from collections import Counter

TOKEN_RE = re.compile(r"[\wʻ’‘'-]+|[.,!?;:]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower().replace("'", "ʻ"))


def make_vocab(tokens: list[str], min_frequency: int = 1) -> dict[str, int]:
    words = [word for word, count in Counter(tokens).items() if count >= min_frequency]
    vocab = {"<unk>": 0}
    vocab.update({word: index + 1 for index, word in enumerate(words)})
    return vocab
