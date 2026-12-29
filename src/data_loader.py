
import torch

from tokenizer import text, encode, decode


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 32
BLOCK_SIZE = 128

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================
# 2. CONVERT TEXT INTO PYTORCH TENSOR
# ==========================================

# Convert the complete text dataset into character IDs
encoded_data = encode(text)

# Store the encoded data as a PyTorch tensor
data = torch.tensor(encoded_data, dtype=torch.long)


# ==========================================
# 3. TRAINING AND VALIDATION SPLIT
# ==========================================

# Use 90% of the data for training
split_index = int(0.90 * len(data))

train_data = data[:split_index]
val_data = data[split_index:]


# ==========================================
# 4. CREATE BATCHES
# ==========================================

def get_batch(
    split,
    batch_size=BATCH_SIZE,
    block_size=BLOCK_SIZE,
    generator=None
):

    # Validate split name
    if split not in ("train", "val"):
        raise ValueError("Split must be 'train' or 'val'")

    # Validate batch size
    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero")

    # Validate block size
    if block_size <= 0:
        raise ValueError("Block size must be greater than zero")

    # Select the required dataset
    source = train_data if split == "train" else val_data

    # Check whether enough data is available
    if len(source) <= block_size:
        raise ValueError(
            f"{split} dataset must contain more than "
            f"{block_size} characters"
        )

    # Generate random starting positions
    ix = torch.randint(
        low=0,
        high=len(source) - block_size,
        size=(batch_size,),
        generator=generator
    )

    # Create input sequences
    x = torch.stack([
        source[i:i + block_size]
        for i in ix
    ])

    # Create target sequences shifted by one character
    y = torch.stack([
        source[i + 1:i + block_size + 1]
        for i in ix
    ])

    # Move batches to the selected device
    x = x.to(DEVICE)
    y = y.to(DEVICE)

    return x, y


# ==========================================
# 5. TEST THE DATA LOADER
# ==========================================

if __name__ == "__main__":

    print("=" * 50)
    print("MINIGPT - DATA LOADER TEST")
    print("=" * 50)

    print("Device:", DEVICE)

    print("\nTotal tokens:", len(data))
    print("Training tokens:", len(train_data))
    print("Validation tokens:", len(val_data))

    # Create a controlled random generator for testing
    test_generator = torch.Generator(device="cpu")
    test_generator.manual_seed(42)

    # Generate a small test batch
    x, y = get_batch(
        split="train",
        batch_size=4,
        block_size=8,
        generator=test_generator
    )

    print("\nInput batch shape:", x.shape)
    print("Target batch shape:", y.shape)

    print("\nFirst input sequence:")
    print(x[0].cpu().tolist())

    print("\nFirst target sequence:")
    print(y[0].cpu().tolist())

    print("\nDecoded input:")
    print(repr(decode(x[0].cpu().tolist())))

    print("\nDecoded target:")
    print(repr(decode(y[0].cpu().tolist())))

    print("\nInput device:", x.device)
    print("Target device:", y.device)

    print("=" * 50)
    print("DATA LOADER TEST COMPLETED")
    print("=" * 50)
