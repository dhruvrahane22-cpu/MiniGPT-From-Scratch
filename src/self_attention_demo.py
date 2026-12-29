
import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import encode, vocab_size


# ==========================================
# 1. CONFIGURATION
# ==========================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

EMBEDDING_DIM = 16
HEAD_SIZE = 16

SAMPLE_TEXT = "First Ci"
BLOCK_SIZE = len(SAMPLE_TEXT)


# ==========================================
# 2. SELF-ATTENTION HEAD
# ==========================================

class SelfAttentionHead(nn.Module):

    def __init__(self, embed_dim, head_size, block_size):
        super().__init__()

        self.head_size = head_size

        # Create Query, Key and Value projections
        self.query = nn.Linear(
            embed_dim, head_size, bias=False
        )

        self.key = nn.Linear(
            embed_dim, head_size, bias=False
        )

        self.value = nn.Linear(
            embed_dim, head_size, bias=False
        )

        # Causal mask: allow current and previous positions
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

    def forward(self, x):

        B, T, C = x.shape

        # Create Query, Key and Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Calculate attention scores
        scores = q @ k.transpose(-2, -1)

        scores = scores * (self.head_size ** -0.5)

        # Block future positions
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Convert scores into probabilities
        attention_weights = F.softmax(
            scores,
            dim=-1
        )

        # Combine information from Value vectors
        output = attention_weights @ v

        return output, attention_weights, q, k, v


# ==========================================
# 3. RUN SELF-ATTENTION DEMONSTRATION
# ==========================================

if __name__ == "__main__":

    # Convert sample text into numerical IDs
    token_ids = torch.tensor(
        [encode(SAMPLE_TEXT)],
        dtype=torch.long,
        device=DEVICE
    )

    # Convert token IDs into embeddings
    embedding_layer = nn.Embedding(
        vocab_size,
        EMBEDDING_DIM
    ).to(DEVICE)

    x = embedding_layer(token_ids)

    # Create a single attention head
    attention_head = SelfAttentionHead(
        embed_dim=EMBEDDING_DIM,
        head_size=HEAD_SIZE,
        block_size=BLOCK_SIZE
    ).to(DEVICE)

    # Run attention
    output, weights, q, k, v = attention_head(x)

    # ======================================
    # 4. DISPLAY RESULTS
    # ======================================

    print("=" * 55)
    print("MINIGPT - SELF ATTENTION DEMONSTRATION")
    print("=" * 55)

    print("Device:", DEVICE)
    print("Sample text:", SAMPLE_TEXT)

    print("\nNumber of characters:", len(SAMPLE_TEXT))

    print("\nToken IDs:")
    print(token_ids.cpu().tolist())

    print("\nInput embedding shape:", x.shape)

    print("\nQuery shape:", q.shape)
    print("Key shape:", k.shape)
    print("Value shape:", v.shape)

    print("\nAttention weights shape:", weights.shape)

    print("\nAttention weight matrix:")

    print(weights[0].detach().cpu().round(decimals=3))

    print("\nSum of attention weights for each position:")

    print(weights[0].sum(dim=-1).detach().cpu())

    # Test whether future positions are blocked
    future_mask = torch.triu(
        torch.ones(
            BLOCK_SIZE,
            BLOCK_SIZE,
            dtype=torch.bool,
            device=DEVICE
        ),
        diagonal=1
    )

    future_weights = weights[0][future_mask]

    print("\nMaximum attention weight on future positions:")

    print(future_weights.max().item())

    print(
        "\nCausal masking successful:",
        torch.all(future_weights == 0).item()
    )

    print("\nOutput shape:", output.shape)

    print("\nOutput device:", output.device)

    print("=" * 55)
    print("SELF-ATTENTION TEST COMPLETED")
    print("=" * 55)
