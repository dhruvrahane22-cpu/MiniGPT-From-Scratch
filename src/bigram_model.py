
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

from tokenizer import vocab_size, encode, decode
from data_loader import get_batch, DEVICE, BLOCK_SIZE


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 64
MAX_ITERS = 3000
EVAL_INTERVAL = 500
EVAL_ITERS = 50
LEARNING_RATE = 0.01

torch.manual_seed(1337)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(1337)


# ==========================================
# 2. BIGRAM LANGUAGE MODEL
# ==========================================

class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()

        # Each character ID maps to 65 prediction scores
        self.token_embedding_table = nn.Embedding(
            vocab_size,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # Convert input IDs into prediction scores
        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            # Flatten predictions and targets
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            # Calculate prediction error
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Get prediction scores
            logits, _ = self(idx)

            # Consider the last character
            logits = logits[:, -1, :]

            # Convert scores into probabilities
            probabilities = F.softmax(logits, dim=-1)

            # Sample the next character
            idx_next = torch.multinomial(
                probabilities,
                num_samples=1
            )

            # Add the generated character
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ==========================================
# 3. MODEL EVALUATION
# ==========================================

@torch.no_grad()
def estimate_loss(model):

    model.eval()

    results = {}

    for split in ["train", "val"]:

        losses = torch.zeros(EVAL_ITERS)

        for k in range(EVAL_ITERS):

            x, y = get_batch(
                split,
                BATCH_SIZE,
                BLOCK_SIZE
            )

            _, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ==========================================
# 4. TRAINING
# ==========================================

def train_model():

    model = BigramLanguageModel().to(DEVICE)

    print("=" * 50)
    print("MINIGPT - BIGRAM LANGUAGE MODEL")
    print("=" * 50)

    print("Device:", DEVICE)
    print("Vocabulary size:", vocab_size)
    print(
        "Model parameters:",
        sum(p.numel() for p in model.parameters())
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    model.train()

    for iteration in range(MAX_ITERS):

        # Evaluate training and validation loss
        if iteration % EVAL_INTERVAL == 0:

            losses = estimate_loss(model)

            print(
                f"Iteration {iteration:4d} | "
                f"Train Loss: {losses['train']:.4f} | "
                f"Validation Loss: {losses['val']:.4f}"
            )

        # Get a training batch
        x, y = get_batch(
            "train",
            BATCH_SIZE,
            BLOCK_SIZE
        )

        # Forward pass
        _, loss = model(x, y)

        # Reset old gradients
        optimizer.zero_grad(set_to_none=True)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

    # Final evaluation
    final_losses = estimate_loss(model)

    print("\nFinal training loss:",
          round(final_losses["train"], 4))

    print("Final validation loss:",
          round(final_losses["val"], 4))

    # Save trained model
    project_root = Path(__file__).resolve().parents[1]

    checkpoint_dir = project_root / "outputs" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / "bigram_model.pth"

    torch.save(model.state_dict(), checkpoint_path)

    print("\nModel saved at:", checkpoint_path)

    return model


# ==========================================
# 5. TEXT GENERATION
# ==========================================

if __name__ == "__main__":

    model = train_model()

    model.eval()

    prompt = "First Citizen:"

    # Encode the starting prompt
    context = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    # Generate new characters
    generated = model.generate(
        context,
        max_new_tokens=300
    )

    # Convert numerical output into text
    generated_text = decode(
        generated[0].cpu().tolist()
    )

    print("\n" + "=" * 50)
    print("GENERATED SHAKESPEARE TEXT")
    print("=" * 50)

    print(generated_text)

    print("=" * 50)
