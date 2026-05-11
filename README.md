 # Byte Pair Encoding (BPE) Tokenizer From Scratch

A minimal implementation of a GPT-style Byte Pair Encoding (BPE) tokenizer written entirely in Python.

This project demonstrates how modern language models tokenize text by:
- converting raw UTF-8 bytes into safe unicode symbols,
- learning merge rules from a training corpus,
- encoding text into token IDs,
- and decoding token IDs back into text.

The tokenizer is implemented from scratch, without external NLP/tokenizer libraries.

---

# Features

- GPT-2 style byte-to-unicode encoding
- Custom BPE training pipeline
- Token encoding & decoding
- Merge-rule learning
- UTF-8 safe tokenization
- Cache-optimized BPE inference
- Simple and educational code structure

---

# Project Structure

```text
.
├── bpe_trainer.py       # Learns BPE merge rules
├── encoder_decoder.py   # Tokenizer implementation
├── utils.py             # Helper utilities
├── tokenizer/
│   ├── merges.txt
│   └── vocab.txt
└── data/
    └── raw_text.txt
```

---

# What is BPE?

## Byte Pair Encoding (BPE)

BPE is a compression-inspired algorithm used by modern NLP models like:
- GPT-2
- GPT-3
- RoBERTa
- LLaMA
- Stable Diffusion

The goal is to break text into subword units instead of full words or individual characters.

This helps solve:
- unknown words,
- rare words,
- multilingual text,
- memory efficiency,
- vocabulary explosion.

---

# Why Subword Tokenization?

Instead of storing every possible word:

```text
"running"
"runner"
"runs"
```

BPE learns reusable pieces:

```text
"run" + "ning"
"run" + "ner"
"run" + "s"
```

This drastically reduces vocabulary size while preserving meaning.

---

# How BPE Works

## Step 1 — Split Words Into Characters

Suppose we have the word:

```text
lowest
```

Initial representation:

```text
l o w e s t </w>
```

`</w>` marks the end of a word.

---

## Step 2 — Count Symbol Pairs

We count adjacent pairs:

```text
(l,o)
(o,w)
(w,e)
(e,s)
(s,t)
(t,</w>)
```

The most frequent pair across the dataset is selected.

---

## Step 3 — Merge The Most Frequent Pair

If `(e,s)` is the most common pair:

```text
e + s → es
```

Now the word becomes:

```text
l o w es t </w>
```

---

## Step 4 — Repeat

The algorithm continues iteratively:

```text
es + t → est
low + est → lowest
```

Over time, frequent patterns become single tokens.

---

# Mathematical View

BPE greedily maximizes pair frequency.

At iteration `t`:

```math
p* = argmax(freq(p))
```

Where:
- `p` = adjacent symbol pair
- `freq(p)` = occurrence count of pair `p`

The selected pair is merged into a new symbol.

This process repeats until:
- a target vocabulary size is reached,
- or no more useful merges exist.

---

# Byte-Level Encoding

Modern tokenizers must support arbitrary UTF-8 text:

```text
English
العربية
中文
😀 emojis
```

Instead of directly tokenizing Unicode characters, this project first converts raw bytes into printable unicode symbols.

This guarantees:
- reversibility,
- UTF-8 safety,
- no unknown byte errors.

---

# Training Pipeline

The training process:

```text
Raw Text
   ↓
UTF-8 Bytes
   ↓
Byte → Unicode Mapping
   ↓
Word Splitting
   ↓
Pair Frequency Counting
   ↓
Greedy Pair Merging
   ↓
Vocabulary + Merge Rules
```

---

# Encoding Process

Text encoding follows these steps:

```text
Input Text
   ↓
UTF-8 Encoding
   ↓
Byte → Unicode Symbols
   ↓
Apply Learned BPE Merges
   ↓
Convert Tokens → IDs
```

Example:

```python
tokenizer.encode("Hello world")
```

Output:

```python
[154, 87, 991, 42]
```

---

# Decoding Process

Decoding reverses the pipeline:

```text
Token IDs
   ↓
Vocabulary Lookup
   ↓
Unicode Symbols
   ↓
Unicode → Bytes
   ↓
UTF-8 Decoding
```

Example:

```python
tokenizer.decode(ids)
```

Output:

```text
Hello world
```

---

# Installation

Clone the repository:

```bash
git clone <repo-url>
cd <repo-name>
```

No external dependencies are required.

Python version:
- Python 3.9+

---

# Training The Tokenizer

Prepare a text corpus:

```text
data/raw_text.txt
```

Run training:

```bash
python bpe_trainer.py
```

Example configuration:

```python
train_bpe(
    "data/raw_text.txt",
    vocab_size=5000,
    min_frequency=2,
    save_dir="tokenizer"
)
```

Generated files:

```text
tokenizer/
├── merges.txt
└── vocab.txt
```

---

# Using The Tokenizer

## Initialize

```python
from encoder_decoder import BPETokenizer

tokenizer = BPETokenizer(
    vocab_path="tokenizer/vocab.txt",
    merges_path="tokenizer/merges.txt"
)
```

---

## Encode Text

```python
ids = tokenizer.encode("Hello GPT")
print(ids)
```

---

## Decode Tokens

```python
text = tokenizer.decode(ids)
print(text)
```

---

# Example

Input:

```text
Machine learning is amazing!
```

Possible tokenization:

```text
["Machine", " learn", "ing", " is", " amaz", "ing", "!"]
```

---

# Complexity Analysis

Let:
- `V` = vocabulary size
- `N` = corpus size

Each training iteration requires:
1. counting adjacent pairs,
2. selecting the best pair,
3. rebuilding vocabulary entries.

Approximate complexity:

```math
O(N × V)
```

Production-grade tokenizers optimize this using:
- heaps,
- incremental updates,
- parallelization,
- Rust/C++ implementations.

This project prioritizes clarity and educational value over maximum performance.

---

# Limitations

Current limitations:
- no special tokens (`<pad>`, `<bos>`, `<eos>`)
- basic regex pre-tokenization
- training can become slow on large corpora
- no parallel processing
- no HuggingFace compatibility layer yet

---

# Future Improvements

Planned upgrades:
- special tokens
- faster pair statistics
- HuggingFace tokenizer export
- streaming corpus training
- multilingual evaluation
- tokenizer benchmarks
- BPE dropout
- SentencePiece-style support

---

# Educational Goal

This project was built to understand:
- how GPT tokenizers work internally,
- how subword tokenization operates,
- why byte-level encoding matters,
- and how language models preprocess text before training.

Instead of relying on existing tokenizer libraries, every major component is implemented manually for learning purposes.

---

# References

- Sennrich et al. — *Neural Machine Translation of Rare Words with Subword Units*
- GPT-2 tokenizer implementation
- OpenAI GPT tokenizer design
- HuggingFace Tokenizers

---

# License

MIT License

---

# Author

Built with Python for educational and research purposes.