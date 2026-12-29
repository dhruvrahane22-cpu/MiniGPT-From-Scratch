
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
FEED_FORWARD_DIM = 4 * EMBEDDING_DIM


# ==========================================
# 2. SINGLE CAUSAL ATTENTION HEAD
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

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(block_size, block_size)
            )
        )

    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1)

        scores = scores / math.sqrt(q.shape[-1])

        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        output = weights @ v

        return output, weights


# ==========================================
# 3. MULTI-HEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads, block_size):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads"
            )

        head_size = embed_dim // num_heads

        self.heads = nn.ModuleList([
            SelfAttentionHead(
                embed_dim,
                head_size,
                block_size
            )
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            num_heads * head_size,
            embed_dim
        )

    def forward(self, x):

        outputs = []
        attention_maps = []

        for head in self.heads:

            output, weights = head(x)

            outputs.append(output)
            attention_maps.append(weights)

        combined = torch.cat(outputs, dim=-1)

        output = self.projection(combined)

        weights = torch.stack(
            attention_maps,
            dim=1
        )

        return output, weights


# ==========================================
# 4. FEED-FORWARD NETWORK
# ==========================================

class FeedForward(nn.Module):

    def __init__(self, embed_dim):
        super().__init__()

        self.network = nn.Sequential(

            # Expand the embedding dimension
            nn.Linear(embed_dim, 4 * embed_dim),

            # Activation function
            nn.ReLU(),

            # Return to the original dimension
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 5. COMPLETE TRANSFORMER BLOCK
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self, embed_dim, num_heads, block_size):
        super().__init__()

        # First Layer Normalization
        self.ln1 = nn.LayerNorm(embed_dim)

        # Multi-Head Self-Attention
        self.attention = MultiHeadAttention(
            embed_dim,
            num_heads,
            block_size
        )

        # Second Layer Normalization
        self.ln2 = nn.LayerNorm(embed_dim)

        # Feed-Forward Network
        self.feed_forward = FeedForward(embed_dim)

    def forward(self, x):

        # Normalize before attention
        normalized1 = self.ln1(x)

        # Apply Multi-Head Attention
        attention_output, attention_weights = self.attention(
            normalized1
        )

        # First residual connection
        after_attention = x + attention_output

        # Normalize before feed-forward network
        normalized2 = self.ln2(after_attention)

        # Apply Feed-Forward Network
        feed_forward_output = self.feed_forward(
            normalized2
        )

        # Second residual connection
        output = after_attention + feed_forward_output

        return (
            output,
            attention_weights,
            normalized1,
            after_attention,
            normalized2,
            feed_forward_output
        )


# ==========================================
# 6. RUN TRANSFORMER DEMONSTRATION
# ==========================================

if __name__ == "__main__":

    # Convert text to token IDs
    token_ids = torch.tensor(
        [encode(SAMPLE_TEXT)],
        dtype=torch.long,
        device=DEVICE
    )

    # Convert token IDs to embeddings
    embedding_layer = nn.Embedding(
        vocab_size,
        EMBEDDING_DIM
    ).to(DEVICE)

    x = embedding_layer(token_ids)

    # Create Transformer Block
    model = TransformerBlock(
        EMBEDDING_DIM,
        NUM_HEADS,
        BLOCK_SIZE
    ).to(DEVICE)

    model.eval()

    with torch.no_grad():

        (
            output,
            attention_weights,
            normalized1,
            after_attention,
            normalized2,
            feed_forward_output
        ) = model(x)

    # ======================================
    # 7. DISPLAY RESULTS
    # ======================================

    print("=" * 60)
    print("MINIGPT - TRANSFORMER BLOCK DEMONSTRATION")
    print("=" * 60)

    print("Device:", DEVICE)
    print("Sample text:", SAMPLE_TEXT)

    print("\nEmbedding dimension:", EMBEDDING_DIM)
    print("Number of attention heads:", NUM_HEADS)
    print("Head dimension:", HEAD_SIZE)
    print("Feed-forward hidden dimension:", FEED_FORWARD_DIM)

    print("\nInput shape:", x.shape)

    print("\nFirst LayerNorm output:", normalized1.shape)

    print("Attention weights:", attention_weights.shape)

    print("After first residual:", after_attention.shape)

    print("Second LayerNorm output:", normalized2.shape)

    print("Feed-forward output:", feed_forward_output.shape)

    print("\nFinal Transformer Block output:", output.shape)

    # Check Layer Normalization
    print("\nLayerNorm checks:")

    print(
        "First normalized token mean:",
        round(normalized1[0, 0].mean().item(), 6)
    )

    print(
        "First normalized token std:",
        round(
            normalized1[0, 0].std(unbiased=False).item(),
            6
        )
    )

    # Check that future positions are blocked
    future_mask = torch.triu(
        torch.ones(
            BLOCK_SIZE,
            BLOCK_SIZE,
            dtype=torch.bool,
            device=DEVICE
        ),
        diagonal=1
    )

    future_weights = attention_weights.masked_select(
        future_mask.unsqueeze(0).unsqueeze(0)
    )

    print("\nCausal masking successful:",
          torch.all(future_weights == 0).item())

    # Check finite outputs
    print("Output contains only finite values:",
          torch.isfinite(output).all().item())

    print(
        "\nTotal Transformer Block parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("\nOutput device:", output.device)

    print("=" * 60)
    print("TRANSFORMER BLOCK TEST COMPLETED")
    print("=" * 60)
