# TF-IDF Keyword Extraction

A dependency-free natural-language-processing mini-project that extracts representative keywords from a collection of documents using term frequency–inverse document frequency (TF-IDF).

## Overview

Keyword extraction helps summarize the themes of documents, support search indexing, and create interpretable features for downstream machine-learning systems. This project implements tokenization, stopword filtering, document-frequency tracking, TF-IDF scoring, deterministic ranking, and a command-line interface from scratch.

## Problem statement

Given multiple text documents, identify the terms that are important within each document while discounting words that occur across the whole collection.

## Features

- Regex-based tokenization with lowercase normalization.
- Configurable stopword filtering.
- Smoothed TF-IDF weighting.
- Deterministic top-k keyword ranking.
- One-document-per-line text input.
- Unit tests for NLP preprocessing, scoring, ties, and validation.

## Technology stack

- Python 3.10+
- Natural language processing
- TF-IDF information retrieval weighting
- Python `re`, `math`, `collections`, and `argparse`
- Standard library only

## Installation

```bash
git clone https://github.com/mohan843/keyword-extraction-tfidf.git
cd keyword-extraction-tfidf
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

Provide a UTF-8 text file containing one document per line. Blank lines are ignored.

## Execution

```bash
python keyword_extractor.py data/documents.txt --top 5
```

## Sample output

```text
Document 1: activation (0.130), functions (0.130), layers (0.130), learn (0.130), networks (0.130)
Document 2: between (0.106), documents (0.106), estimating (0.106), indexed (0.106), information (0.106)
Document 3: calibrating (0.130), conformal (0.130), coverage (0.130), distribution-free (0.130), guarantees (0.130)
```

Exact scores depend on the corpus, stopwords, and requested number of keywords.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

For each document, term frequency measures how often a term occurs relative to the document length. Inverse document frequency assigns lower weight to terms appearing in many documents. The implementation uses smoothed IDF `log((1 + N) / (1 + df)) + 1`, multiplies it by normalized term frequency, and sorts by descending score with alphabetical tie-breaking.

## Limitations and responsible use

TF-IDF captures lexical importance, not meaning. It can miss synonyms, multiword concepts, spelling variants, and context. Tokenization is English-oriented and the default stopword list is intentionally small. Do not use extracted keywords as an unbiased summary without reviewing domain-specific language and potential sensitive content.

## Future improvements

- Add stemming, lemmatization, and configurable language stopword lists.
- Support phrase and n-gram extraction.
- Add maximal marginal relevance for diversity.
- Compare TF-IDF keywords with TextRank and embedding-based methods.
- Export JSON, CSV, and searchable inverted-index formats.
