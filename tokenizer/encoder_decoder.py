import re
from functools import lru_cache
from utils import bytes_to_unicode, get_pairs, read_text


class BPETokenizer:
    def __init__(self, vocab_path, merges_path):
        # === Load vocab ===
        with open(vocab_path, "r", encoding="utf-8") as f:
            tokens = [line.strip() for line in f if line.strip()]
        self.encoder = {token: idx for idx, token in enumerate(tokens)}
        self.decoder = {idx: token for token, idx in self.encoder.items()}

        # === Load merges ===
        with open(merges_path, "r", encoding="utf-8") as f:
            merges = f.read().splitlines()[1:]  # skip '#version: 0.2'
        merges = [tuple(line.split()) for line in merges]
        self.bpe_ranks = dict(zip(merges, range(len(merges))))

        # === Byte mappings ===
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

    @lru_cache(maxsize=None)
    def bpe(self, token):
        word = tuple(token)
        pairs = get_pairs(word)
        if not pairs:
            return token

        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float('inf')))
            if bigram not in self.bpe_ranks:
                break

            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break

                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1

            word = tuple(new_word)
            if len(word) == 1:
                break
            else:
                pairs = get_pairs(word)

        return " ".join(word)

    def encode(self, text):
        """
        Converts text → list of token IDs.
        """
        # 1️⃣ Convert bytes to unicode symbols
        text_bytes = [self.byte_encoder[b] for b in text.encode("utf-8")]
        text = ''.join(text_bytes)

        # 2️⃣ Split into words (keeping spaces)
        tokens = re.findall(r"\S+\s*", text)

        # 3️⃣ Apply BPE merges
        bpe_tokens = []
        for token in tokens:
            bpe_result = self.bpe(token).split(' ')
            bpe_tokens.extend(bpe_result)

        # 4️⃣ Convert tokens to IDs
        token_ids = [self.encoder[tok] for tok in bpe_tokens if tok in self.encoder]
        return token_ids

    def decode(self, token_ids):
        """
        Converts list of token IDs → text.
        """
        # 1️⃣ Convert IDs → tokens
        tokens = [self.decoder[i] for i in token_ids]
        text = ''.join(tokens)

        # 2️⃣ Convert unicode back to bytes
        byte_list = [self.byte_decoder[c] for c in text]
        return bytes(byte_list).decode('utf-8', errors='replace')
