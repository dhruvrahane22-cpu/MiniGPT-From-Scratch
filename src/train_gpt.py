
import csv
import time
from pathlib import Path

import torch
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from gpt_model import (
    MiniGPT,
    N_EMBD,
    N_HEAD,
    N_LAYER,
    DROPOUT
)

from tokenizer import vocab_size, encode, decode

from data_loader import DEVICE, BLOCK_SIZE, get_batch


# ==========================================
# 1. TRAINING CONFIGURATION
# ==========================================

BATCH_SIZE = 64

MAX_ITERS = 5000

EVAL_INTERVAL = 500

EVAL_ITERS = 50

LEARNING_RATE = 3e-4

WEIGHT_DECAY = 0.01

GRAD_CLIP = 1.0

MAX_NEW_TOKENS = 500

SEED = 1337


# ==========================================
# 2. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = CHECKPOINT_DIR / "best_gpt_model.pth"

FINAL_MODEL_PATH = CHECKPOINT_DIR / "final_gpt_model.pth"

LOSS_CSV_PATH = PROJECT_ROOT / "outputs" / "training_history.csv"

LOSS_PLOT_PATH = FIGURE_DIR / "gpt_training_loss.png"

GENERATED_TEXT_PATH = PROJECT_ROOT / "outputs" / "generated_text.txt"


# ==========================================
# 3. REPRODUCIBILITY
# ==========================================

# Set random seeds
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# Separate random generators for batch sampling
train_generator = torch.Generator(device="cpu")
train_generator.manual_seed(SEED)

eval_generators = {
    "train": torch.Generator(device="cpu"),
    "val": torch.Generator(device="cpu")
}

eval_generators["train"].manual_seed(SEED + 1)
eval_generators["val"].manual_seed(SEED + 2)


# ==========================================
# 4. CREATE THE MODEL
# ==========================================

def create_model():

    model = MiniGPT(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        embed_dim=N_EMBD,
        num_heads=N_HEAD,
        num_layers=N_LAYER,
        dropout=DROPOUT
    )

    return model.to(DEVICE)


# ==========================================
# 5. EVALUATE TRAINING AND VALIDATION LOSS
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
                batch_size=BATCH_SIZE,
                block_size=BLOCK_SIZE,
                generator=eval_generators[split]
            )

            _, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ==========================================
# 6. SAVE MODEL CHECKPOINT
# ==========================================

def save_checkpoint(model, optimizer, iteration, val_loss, path):

    # Model architecture configuration
    model_config = {

        "vocab_size": vocab_size,

        "block_size": BLOCK_SIZE,

        "embed_dim": N_EMBD,

        "num_heads": N_HEAD,

        "num_layers": N_LAYER,

        "dropout": DROPOUT

    }

    # Training configuration
    training_config = {

        "batch_size": BATCH_SIZE,

        "max_iterations": MAX_ITERS,

        "evaluation_interval": EVAL_INTERVAL,

        "evaluation_batches": EVAL_ITERS,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "gradient_clip": GRAD_CLIP,

        "random_seed": SEED

    }

    checkpoint = {

        "iteration": iteration,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "validation_loss": val_loss,

        "model_config": model_config,

        "training_config": training_config,

        "torch_version": str(torch.__version__),

        "device_used": DEVICE

    }

    torch.save(checkpoint, path)


# ==========================================
# 7. TRAINING FUNCTION
# ==========================================

def train_model():

    print("=" * 60)
    print("MINIGPT - FULL MODEL TRAINING")
    print("=" * 60)

    print("\nDevice:", DEVICE)

    print("Vocabulary size:", vocab_size)

    print("Context length:", BLOCK_SIZE)

    print("Batch size:", BATCH_SIZE)

    print("Maximum iterations:", MAX_ITERS)

    print("Learning rate:", LEARNING_RATE)

    print("Weight decay:", WEIGHT_DECAY)

    print("Gradient clipping:", GRAD_CLIP)

    print("Random seed:", SEED)

    print("Transformer blocks:", N_LAYER)

    print("Attention heads:", N_HEAD)

    print("Embedding dimension:", N_EMBD)

    # Create model
    model = create_model()

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", total_params)

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    history = []

    best_val_loss = float("inf")

    start_time = time.time()

    model.train()

    print("\nStarting training...\n")

    # ======================================
    # TRAINING LOOP
    # ======================================

    for iteration in range(MAX_ITERS):

        # Evaluate model periodically
        if iteration % EVAL_INTERVAL == 0:

            losses = estimate_loss(model)

            train_loss = losses["train"]

            val_loss = losses["val"]

            history.append({

                "iteration": iteration,

                "train_loss": train_loss,

                "val_loss": val_loss

            })

            elapsed = time.time() - start_time

            print(
                f"Iteration {iteration:5d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Time: {elapsed:.1f}s"
            )

            # Save best model
            if val_loss < best_val_loss:

                best_val_loss = val_loss

                save_checkpoint(
                    model,
                    optimizer,
                    iteration,
                    val_loss,
                    BEST_MODEL_PATH
                )

                print("  Best checkpoint updated.")

        # Get training batch
        x, y = get_batch(
            "train",
            batch_size=BATCH_SIZE,
            block_size=BLOCK_SIZE,
            generator=train_generator
        )

        # Forward pass
        logits, loss = model(x, y)

        # Clear gradients
        optimizer.zero_grad(set_to_none=True)

        # Backpropagation
        loss.backward()

        # Clip gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        # Update parameters
        optimizer.step()

    # ======================================
    # FINAL EVALUATION
    # ======================================

    final_losses = estimate_loss(model)

    history.append({

        "iteration": MAX_ITERS,

        "train_loss": final_losses["train"],

        "val_loss": final_losses["val"]

    })

    # Save final model
    save_checkpoint(
        model,
        optimizer,
        MAX_ITERS,
        final_losses["val"],
        FINAL_MODEL_PATH
    )

    # Update best checkpoint if final model is better
    if final_losses["val"] < best_val_loss:

        best_val_loss = final_losses["val"]

        save_checkpoint(
            model,
            optimizer,
            MAX_ITERS,
            best_val_loss,
            BEST_MODEL_PATH
        )

    total_time = time.time() - start_time

    print("\n" + "=" * 60)

    print("TRAINING COMPLETED")

    print("=" * 60)

    print("Final training loss:", round(final_losses["train"], 4))

    print("Final validation loss:", round(final_losses["val"], 4))

    print("Best validation loss:", round(best_val_loss, 4))

    print("Total training time:", round(total_time, 2), "seconds")

    print("\nFinal checkpoint:", FINAL_MODEL_PATH)

    print("Best checkpoint:", BEST_MODEL_PATH)

    return model, history


# ==========================================
# 8. SAVE TRAINING HISTORY
# ==========================================

def save_history(history):

    with open(
        LOSS_CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "iteration",
                "train_loss",
                "val_loss"
            ]
        )

        writer.writeheader()

        writer.writerows(history)

    print("\nTraining history saved:", LOSS_CSV_PATH)


# ==========================================
# 9. PLOT TRAINING AND VALIDATION LOSS
# ==========================================

def plot_loss(history):

    iterations = [
        item["iteration"]
        for item in history
    ]

    train_losses = [
        item["train_loss"]
        for item in history
    ]

    val_losses = [
        item["val_loss"]
        for item in history
    ]

    plt.figure(figsize=(10, 6))

    plt.plot(
        iterations,
        train_losses,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        iterations,
        val_losses,
        marker="o",
        label="Validation Loss"
    )

    plt.xlabel("Training Iterations")

    plt.ylabel("Cross-Entropy Loss")

    plt.title("MiniGPT Training and Validation Loss")

    plt.legend()

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        LOSS_PLOT_PATH,
        dpi=300
    )

    plt.close()

    print("Loss graph saved:", LOSS_PLOT_PATH)


# ==========================================
# 10. GENERATE SHAKESPEARE TEXT
# ==========================================

def generate_text(model):

    model.eval()

    prompt = "First Citizen:"

    context = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    generated_ids = model.generate(
    context,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=0.8,
    top_k=10
    )

    generated_text = decode(
        generated_ids[0].cpu().tolist()
    )

    with open(
        GENERATED_TEXT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(generated_text)

    print("\n" + "=" * 60)

    print("MINIGPT - GENERATED TEXT")

    print("=" * 60)

    print(generated_text)

    print("\nGenerated text saved:", GENERATED_TEXT_PATH)


# ==========================================
# 11. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    model, history = train_model()

    save_history(history)

    plot_loss(history)

    generate_text(model)

    print("\nALL TRAINING TASKS COMPLETED SUCCESSFULLY")
