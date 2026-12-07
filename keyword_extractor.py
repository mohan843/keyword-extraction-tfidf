"""Extract representative keywords from documents with TF-IDF."""
from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

TOKEN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z0-9'-]{1,}")
DEFAULT_STOPWORDS = frozenset("a an and are as at be by for from has have in is it of on or that the this to was were with".split())


def tokenize(text: str, stopwords: set[str] | frozenset[str] = DEFAULT_STOPWORDS) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text) if token.lower() not in stopwords]


def extract_keywords(documents: Sequence[str], top_n: int = 5, stopwords: set[str] | frozenset[str] = DEFAULT_STOPWORDS) -> list[list[tuple[str, float]]]:
    if not documents or top_n <= 0:
        raise ValueError("documents must be non-empty and top_n must be positive")
    tokenized = [tokenize(document, stopwords) for document in documents]
    document_frequency = Counter(token for tokens in tokenized for token in set(tokens))
    total_documents = len(documents)
    results = []
    for tokens in tokenized:
        counts = Counter(tokens)
        total_terms = len(tokens) or 1
        scored = []
        for term, count in counts.items():
            tf = count / total_terms
            idf = math.log((1 + total_documents) / (1 + document_frequency[term])) + 1
            scored.append((term, tf * idf))
        results.append(sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:top_n])
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 text file with one document per line")
    parser.add_argument("--top", type=int, default=5, dest="top_n")
    args = parser.parse_args()
    documents = [line.strip() for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    for index, keywords in enumerate(extract_keywords(documents, args.top_n), 1):
        formatted = ", ".join(f"{term} ({score:.3f})" for term, score in keywords)
        print(f"Document {index}: {formatted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
