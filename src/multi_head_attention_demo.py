
import math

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

SAMPLE_TEXT = "First Ci"

EMBEDDING_DIM = 16
NUM_HEADS = 4
HEAD_SIZE = EMBEDDING_DIM // NUM_HEADS

BLOCK_SIZE = len(SAMPLE_TEXT)


# ==========================================
# 2. SINGLE SELF-ATTENTION HEAD
# ==========================================

class SelfAttentionHead(nn.Module):

    def __init__(self, embed_dim, head_size, block_size):
        super().__init__()

        self.query = nn.Linear(
            embed_dim, head_size, bias=False
        )

        self.key = nn.Linear(
            embed_dim, head_size, bias=False
        )

        self.value = nn.Linear(
            embed_dim, head_size, bias=False
        )

        # Causal attention mask
        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(block_size, block_size)
            )
        )

    def forward(self, x):

        B, T, C = x.shape

        # Generate Query, Key and Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Calculate attention scores
        scores = q @ k.transpose(-2, -1)

        # Scale attention scores
        scores = scores / math.sqrt(q.shape[-1])

        # Prevent attention to future positions
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        # Calculate attention probabilities
        weights = F.softmax(scores, dim=-1)

        # Combine Value vectors
        output = weights @ v

        return output, weights


# ==========================================
# 3. MULTI-HEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        embed_dim,
        num_heads,
        block_size
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads."
            )

        head_size = embed_dim // num_heads

        # Create multiple independent attention heads
        self.heads = nn.ModuleList([
            SelfAttentionHead(
                embed_dim,
                head_size,
                block_size
            )
            for _ in range(num_heads)
        ])

        # Combine the outputs of all heads
        self.projection = nn.Linear(
            num_heads * head_size,
            embed_dim
        )

    def forward(self, x):

        head_outputs = []
        attention_maps = []

        # Execute all attention heads
        for head in self.heads:

            output, weights = head(x)

            head_outputs.append(output)
            attention_maps.append(weights)

        # Combine outputs along the feature dimension
        combined = torch.cat(
            head_outputs,
            dim=-1
        )

        # Final linear projection
        output = self.projection(combined)

        # Combine attention maps for inspection
        weights = torch.stack(
            attention_maps,
            dim=1
        )

        return output, weights


# ==========================================
# 4. RUN DEMONSTRATION
# ==========================================

if __name__ == "__main__":

    # Convert text into numerical token IDs
    token_ids = torch.tensor(
        [encode(SAMPLE_TEXT)],
        dtype=torch.long,
        device=DEVICE
    )

    # Convert IDs into embedding vectors
    embedding_layer = nn.Embedding(
        vocab_size,
        EMBEDDING_DIM
    ).to(DEVICE)

    x = embedding_layer(token_ids)

    # Create Multi-Head Attention
    model = MultiHeadAttention(
        embed_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        block_size=BLOCK_SIZE
    ).to(DEVICE)

    # Execute attention
    output, weights = model(x)

    # ======================================
    # 5. DISPLAY RESULTS
    # ======================================

    print("=" * 55)
    print("MINIGPT - MULTI-HEAD ATTENTION")
    print("=" * 55)

    print("Device:", DEVICE)
    print("Sample text:", SAMPLE_TEXT)

    print("\nVocabulary size:", vocab_size)
    print("Embedding dimension:", EMBEDDING_DIM)
    print("Number of heads:", NUM_HEADS)
    print("Dimension per head:", HEAD_SIZE)

    print("\nInput shape:", x.shape)

    print("\nAttention weights shape:", weights.shape)

    print("\nCombined output shape:", output.shape)

    # Display attention weights for each head
    for i in range(NUM_HEADS):

        print(f"\nAttention weights - Head {i + 1}:")

        print(
            weights[0, i]
            .detach()
            .cpu()
            .round(decimals=3)
        )

    # ======================================
    # 6. VALIDATE ATTENTION
    # ======================================

    # Each row should sum to 1
    row_sums = weights.sum(dim=-1)

    print("\nAttention row sums:")
    print(row_sums[0].detach().cpu().round(decimals=4))

    row_sums_valid = torch.allclose(
        row_sums,
        torch.ones_like(row_sums),
        atol=1e-6
    )

    # Check that future positions receive zero attention
    future_mask = torch.triu(
        torch.ones(
            BLOCK_SIZE,
            BLOCK_SIZE,
            dtype=torch.bool,
            device=DEVICE
        ),
        diagonal=1
    )

    future_weights = weights.masked_select(
        future_mask.unsqueeze(0).unsqueeze(0)
    )

    future_attention_valid = torch.all(
        future_weights == 0
    ).item()

    print("\nAttention rows sum to 1:", row_sums_valid)

    print(
        "Future positions blocked:",
        future_attention_valid
    )

    print("\nOutput device:", output.device)

    print("\nTrainable parameters:",
          sum(p.numel() for p in model.parameters()))

    print("=" * 55)
    print("MULTI-HEAD ATTENTION TEST COMPLETED")
    print("=" * 55)
