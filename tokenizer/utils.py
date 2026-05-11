import re

# === 1. Byte <-> Unicode mapping (used by GPT-2) ===
def bytes_to_unicode():
    """
    Maps bytes (0–255) to unique unicode characters.
    Ensures that all bytes can be converted to printable unicode symbols.
    """
    bs = list(range(ord("!"), ord("~")+1)) \
       + list(range(ord("¡"), ord("¬")+1)) \
       + list(range(ord("®"), ord("ÿ")+1))

    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(c) for c in cs]
    return dict(zip(bs, cs))


# === 2. Get symbol pairs in a word ===
def get_pairs(word):
    """
    Given a word (tuple of symbols), return all adjacent symbol pairs.
    Example: ('l', 'o', 'w', '</w>') -> {('l','o'), ('o','w'), ('w','</w>')}
    """
    pairs = set()
    prev_char = word[0]
    for char in word[1:]:
        pairs.add((prev_char, char))
        prev_char = char
    return pairs


# === 3. Regex for token splitting ===
token_pattern = re.compile(r"\S+\s*")


# === 4. File utilities ===
def read_text(file_path):
    """Reads text file safely with UTF-8 encoding."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def save_list(file_path, lines):
    """Saves a list of strings to a text file (one per line)."""
    with open(file_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def load_list(file_path):
    """Loads a text file as a list of lines."""
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f.readlines()]
