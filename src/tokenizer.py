
from pathlib import Path


# ==========================================
# 1. LOAD THE DATASET
# ==========================================

# Locate the project folder automatically
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset location
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "input.txt"

# Read the complete text file
text = DATA_PATH.read_text(encoding="utf-8")


# ==========================================
# 2. CREATE THE VOCABULARY
# ==========================================

# Extract all unique characters and sort them
chars = sorted(set(text))

# Total number of unique characters
vocab_size = len(chars)

# Character-to-integer mapping
stoi = {ch: i for i, ch in enumerate(chars)}

# Integer-to-character mapping
itos = {i: ch for i, ch in enumerate(chars)}


# ==========================================
# 3. ENCODING FUNCTION
# ==========================================

def encode(input_text: str) -> list[int]:
    """
    Convert a text string into a list of integer IDs.
    """

    unknown_chars = set(input_text) - set(stoi)

    if unknown_chars:
        raise ValueError(
            f"Unknown characters found: {unknown_chars}"
        )

    return [stoi[ch] for ch in input_text]


# ==========================================
# 4. DECODING FUNCTION
# ==========================================

def decode(token_ids: list[int]) -> str:
    """
    Convert a list of integer IDs back into text.
    """

    try:
        return "".join(itos[token_id] for token_id in token_ids)

    except KeyError as error:
        raise ValueError(
            f"Unknown token ID: {error.args[0]}"
        ) from error


# ==========================================
# 5. TEST THE TOKENIZER
# ==========================================

if __name__ == "__main__":

    sample_text = text[:100]

    # Convert text into numerical IDs
    encoded_text = encode(sample_text)

    # Convert numerical IDs back into text
    decoded_text = decode(encoded_text)

    print("=" * 50)
    print("MINIGPT - TOKENIZER TEST")
    print("=" * 50)

    print("Total characters:", len(text))
    print("Vocabulary size:", vocab_size)

    print("\nOriginal text:")
    print(repr(sample_text))

    print("\nEncoded text:")
    print(encoded_text)

    print("\nDecoded text:")
    print(repr(decoded_text))

    print("\nEncoding and decoding successful:",
          sample_text == decoded_text)

    print("=" * 50)
