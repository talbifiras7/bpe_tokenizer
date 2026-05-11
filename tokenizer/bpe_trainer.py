import re
from collections import Counter
from tokenizer.utils import bytes_to_unicode, get_pairs, read_text, save_list

def train_bpe(data_path, vocab_size=50000, min_frequency=2, save_dir="tokenizer"):
    
    text = read_text(data_path)

    byte_encoder = bytes_to_unicode()
    text_bytes = [byte_encoder[b] for b in text.encode("utf-8")]
    text = ''.join(text_bytes)

    words = text.strip().split()
    vocab = Counter(words)

    vocab = {tuple(word) + ("</w>",): freq for word, freq in vocab.items()}

    merges = []
    while len(vocab) < vocab_size:
        pairs = Counter()
        for word, freq in vocab.items():
            for pair in get_pairs(word):
                pairs[pair] += freq


        if not pairs:
            break

        best_pair = max(pairs, key=pairs.get)
        merges.append(best_pair)

        new_vocab = {}
        bigram = re.escape(' '.join(best_pair))
        pattern = re.compile(r'(?<!\S)' + bigram.replace(' ', r'\s') + r'(?!\S)')

        for word, freq in vocab.items():
            w = ' '.join(word)
            w_new = pattern.sub(''.join(best_pair), w)
            new_vocab[tuple(w_new.split(' '))] = freq

        vocab = new_vocab

        if len(merges) % 100 == 0:
            print(f"  {len(merges)} merges learned...")

        if len(merges) >= vocab_size:
            break

    merge_lines = ["#version: 0.2"] + [' '.join(pair) for pair in merges]
    save_list(f"{save_dir}/merges.txt", merge_lines)

    tokens = set()
    for word in vocab.keys():
        tokens.update(word)
    tokens = sorted(list(tokens))
    save_list(f"{save_dir}/vocab.txt", tokens)




if __name__ == "__main__":
    train_bpe("data/data.txt", vocab_size=5000, min_frequency=2, save_dir="tokenizer")  