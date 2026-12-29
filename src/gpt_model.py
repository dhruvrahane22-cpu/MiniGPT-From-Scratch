
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import vocab_size
from data_loader import DEVICE, BLOCK_SIZE, get_batch


# ==========================================
# 1. GPT CONFIGURATION
# ==========================================

N_EMBD = 128
N_HEAD = 4
N_LAYER = 2
DROPOUT = 0.1


# ==========================================
# 2. CAUSAL SELF-ATTENTION HEAD
# ==========================================

class SelfAttentionHead(nn.Module):

    def __init__(self, embed_dim, head_size, block_size, dropout):
        super().__init__()

        self.query = nn.Linear(embed_dim, head_size, bias=False)
        self.key = nn.Linear(embed_dim, head_size, bias=False)
        self.value = nn.Linear(embed_dim, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1)

        scores = scores * (q.shape[-1] ** -0.5)

        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)

        weights = self.dropout(weights)

        output = weights @ v

        return output


# ==========================================
# 3. MULTI-HEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads, block_size, dropout):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                "Embedding dimension must be divisible by number of heads."
            )

        head_size = embed_dim // num_heads

        self.heads = nn.ModuleList([
            SelfAttentionHead(
                embed_dim,
                head_size,
                block_size,
                dropout
            )
            for _ in range(num_heads)
        ])

        self.projection = nn.Linear(
            embed_dim,
            embed_dim
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        outputs = [head(x) for head in self.heads]

        combined = torch.cat(outputs, dim=-1)

        output = self.projection(combined)

        return self.dropout(output)


# ==========================================
# 4. FEED-FORWARD NETWORK
# ==========================================

class FeedForward(nn.Module):

    def __init__(self, embed_dim, dropout):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(embed_dim, 4 * embed_dim),

            nn.GELU(),

            nn.Linear(4 * embed_dim, embed_dim),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 5. TRANSFORMER BLOCK
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self, embed_dim, num_heads, block_size, dropout):
        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)

        self.attention = MultiHeadAttention(
            embed_dim,
            num_heads,
            block_size,
            dropout
        )

        self.ln2 = nn.LayerNorm(embed_dim)

        self.feed_forward = FeedForward(
            embed_dim,
            dropout
        )

    def forward(self, x):

        # First residual connection
        x = x + self.attention(self.ln1(x))

        # Second residual connection
        x = x + self.feed_forward(self.ln2(x))

        return x


# ==========================================
# 6. COMPLETE MINIGPT MODEL
# ==========================================

class MiniGPT(nn.Module):

    def __init__(
        self,
        vocab_size,
        block_size,
        embed_dim,
        num_heads,
        num_layers,
        dropout
    ):
        super().__init__()

        self.block_size = block_size

        # Character token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            block_size,
            embed_dim
        )

        # Stack Transformer blocks
        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embed_dim,
                num_heads,
                block_size,
                dropout
            )
            for _ in range(num_layers)
        ])

        # Final Layer Normalization
        self.final_layer_norm = nn.LayerNorm(embed_dim)

        # Predict scores for all possible characters
        self.language_model_head = nn.Linear(
            embed_dim,
            vocab_size
        )

        # Initialize model parameters
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):

        if isinstance(module, nn.Linear):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            torch.nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        if T > self.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block size {self.block_size}"
            )

        # Create positional IDs
        positions = torch.arange(
            T,
            device=idx.device
        )

        # Obtain token and position embeddings
        token_emb = self.token_embedding(idx)

        position_emb = self.position_embedding(positions)

        # Combine both embeddings
        x = token_emb + position_emb

        # Pass through Transformer blocks
        x = self.blocks(x)

        # Final normalization
        x = self.final_layer_norm(x)

        # Generate vocabulary prediction scores
        logits = self.language_model_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.reshape(B * T, C)

            targets = targets.reshape(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    
    
    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None
    ):

        # Validate temperature
        if temperature <= 0:
            raise ValueError(
                "Temperature must be greater than zero."
            )

        # Validate top_k
        if top_k is not None and top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero or None."
            )

        self.eval()

        for _ in range(max_new_tokens):

            # Keep only the latest context
            idx_cond = idx[:, -self.block_size:]

            # Get model predictions
            logits, _ = self(idx_cond)

            # Use predictions from the last position
            logits = logits[:, -1, :]

            # Adjust randomness using temperature
            logits = logits / temperature

            # Apply Top-K filtering
            if top_k is not None:

                k = min(top_k, logits.size(-1))

                # Find the Kth highest score
                top_values, _ = torch.topk(
                    logits,
                    k,
                    dim=-1
                )

                # Get the lowest score among top K
                threshold = top_values[:, -1].unsqueeze(-1)

                # Remove all scores outside top K
                logits = logits.masked_fill(
                    logits < threshold,
                    float("-inf")
                )

            # Convert scores into probabilities
            probabilities = F.softmax(
                logits,
                dim=-1
            )

            # Sample the next character
            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Append generated character
            idx = torch.cat(
                (idx, next_token),
                dim=1
            )

        return idx




# ==========================================
# 7. TEST THE COMPLETE GPT MODEL
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("MINIGPT - COMPLETE GPT MODEL TEST")
    print("=" * 60)

    # Set reproducible random seed
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # Initialize model
    model = MiniGPT(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        embed_dim=N_EMBD,
        num_heads=N_HEAD,
        num_layers=N_LAYER,
        dropout=DROPOUT
    ).to(DEVICE)

    print("\nDevice:", DEVICE)

    print("Vocabulary size:", vocab_size)
    print("Context length:", BLOCK_SIZE)
    print("Embedding dimension:", N_EMBD)
    print("Attention heads:", N_HEAD)
    print("Transformer blocks:", N_LAYER)
    print("Dropout:", DROPOUT)

    # Count trainable parameters
    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTotal trainable parameters:", total_parameters)

    # Get a sample batch
    x, y = get_batch(
        "train",
        batch_size=4,
        block_size=BLOCK_SIZE
    )

    # Forward pass
    logits, loss = model(x, y)

    print("\nInput shape:", x.shape)
    print("Target shape:", y.shape)
    print("Logits shape:", logits.shape)

    print("\nInitial loss:", round(loss.item(), 4))

    # Check backpropagation
    model.zero_grad(set_to_none=True)

    loss.backward()

    gradient_exists = all(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad
    )

    print("Gradient calculation successful:", gradient_exists)

    # Check output values
    print(
        "Logits contain finite values:",
        torch.isfinite(logits).all().item()
    )

    print("Output device:", logits.device)

    print("\n" + "=" * 60)
    print("COMPLETE GPT MODEL TEST SUCCESSFUL")
    print("=" * 60)
