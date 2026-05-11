import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from tokenizer.bpe_trainer import train_bpe
from tokenizer.encoder_decoder import BPETokenizer


# === 1. Prepare paths ===
data_path = "data/text.txt"
save_dir = "tokenizer"

# === 2. Train tokenizer if vocab files don't exist ===
vocab_path = os.path.join(save_dir, "vocab.txt")
merges_path = os.path.join(save_dir, "merges.txt")

if not (os.path.exists(vocab_path) and os.path.exists(merges_path)):
    print("Training tokenizer...")
    train_bpe(data_path, vocab_size=200, min_frequency=2, save_dir=save_dir)
else:
    print("Using existing tokenizer files...")

# === 3. Load tokenizer ===
tokenizer = BPETokenizer(vocab_path, merges_path)

# Test samples

samples = [
    "Hello world!",
    "Tokenizer test 123",
    "To be, or not to be.",
    "😀 emojis work?",
    "Multiple     spaces",
    "New\nline\ntest",
    "The quick brown fox jumps over the lazy dog.",
]

# ==============================
# Encode / Decode validation
# ==============================
print("=" * 60)
print("BPE TOKENIZER VALIDATION")
print("=" * 60)

success = 0

for i, text in enumerate(samples, 1):

    print(f"\nTEST {i}")
    print("-" * 60)

    try:
        # Encode
        token_ids = tokenizer.encode(text)

        # Decode
        decoded_text = tokenizer.decode(token_ids)

        # Validation
        match = text == decoded_text

        if match:
            success += 1

        # Print results
        print("Original Text:")
        print(repr(text))

        print("\nToken IDs:")
        print(token_ids)

        print("\nDecoded Text:")
        print(repr(decoded_text))

        print("\nMatch:")
        print(match)

        print("\nToken Count:")
        print(len(token_ids))

    except Exception as e:
        print("ERROR:", str(e))

# ==============================
# Final Score
# ==============================
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"Passed: {success}/{len(samples)}")

accuracy = (success / len(samples)) * 100
print(f"Accuracy: {accuracy:.2f}%")

# ==============================
# Shakespeare test
# ==============================
print("\n" + "=" * 60)
print("SHAKESPEARE SAMPLE TEST")
print("=" * 60)

sample_text = """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
"""

token_ids = tokenizer.encode(sample_text)
decoded_text = tokenizer.decode(token_ids)

print("\nOriginal:")
print(sample_text)

print("\nEncoded IDs (first 50):")
print(token_ids[:50])

print("\nDecoded:")
print(decoded_text)

print("\nReconstruction Match:")
print(sample_text == decoded_text)

print("\nCompression Info:")
print("Characters :", len(sample_text))
print("Tokens     :", len(token_ids))

if len(token_ids) > 0:
    ratio = len(sample_text) / len(token_ids)
    print(f"Chars/Token: {ratio:.2f}")

print("\nDone.")