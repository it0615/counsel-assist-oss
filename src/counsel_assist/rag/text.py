from __future__ import annotations

import hashlib
import math
import re
from collections import Counter


TOKEN_RE = re.compile(r"[가-힣]+|[A-Za-z]+|\d+(?:[,.]\d+)*")


def tokenize(text: str) -> list[str]:
    base = [token.lower().replace(",", "") for token in TOKEN_RE.findall(text)]
    korean_bigrams: list[str] = []
    for token in base:
        if re.fullmatch(r"[가-힣]+", token) and len(token) >= 2:
            korean_bigrams.extend(token[index : index + 2] for index in range(len(token) - 1))
    return base + korean_bigrams


def hashed_embedding(text: str, dimensions: int = 256) -> list[float]:
    vector = [0.0] * dimensions
    counts = Counter(tokenize(text))
    for token, count in counts.items():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        index = value % dimensions
        sign = 1.0 if value & 1 else -1.0
        vector[index] += sign * (1.0 + math.log(count))
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def normalized_overlap(query: str, text: str) -> float:
    query_tokens = set(tokenize(query))
    text_tokens = set(tokenize(text))
    if not query_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / len(query_tokens)
