
import math
from pathlib import Path

import torch

from tokenizer import vocab_size, encode, decode
from data_loader import DEVICE, BLOCK_SIZE, get_batch

from bigram_model import BigramLanguageModel
from gpt_model import MiniGPT


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 64
EVAL_BATCHES = 50
GENERATE_TOKENS = 300

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BIGRAM_PATH = PROJECT_ROOT / "outputs" / "checkpoints" / "bigram_model.pth"

GPT_PATH = PROJECT_ROOT / "outputs" / "checkpoints" / "best_gpt_model.pth"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CREATE FIXED EVALUATION BATCHES
# ==========================================

def create_evaluation_batches(split, seed):

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    batches = []

    for _ in range(EVAL_BATCHES):

        x, y = get_batch(
            split,
            batch_size=BATCH_SIZE,
            block_size=BLOCK_SIZE,
            generator=generator
        )

        batches.append((x, y))

    return batches


# ==========================================
# 3. CALCULATE MODEL LOSS
# ==========================================

@torch.no_grad()
def calculate_loss(model, batches):

    model.eval()

    losses = []

    for x, y in batches:

        _, loss = model(x, y)

        losses.append(loss.item())

    mean_loss = sum(losses) / len(losses)

    std_loss = torch.tensor(losses).std(
        unbiased=False
    ).item()

    return mean_loss, std_loss


# ==========================================
# 4. LOAD TRAINED BIGRAM MODEL
# ==========================================

def load_bigram():

    if not BIGRAM_PATH.exists():
        raise FileNotFoundError(
            f"Bigram checkpoint not found: {BIGRAM_PATH}"
        )

    model = BigramLanguageModel().to(DEVICE)

    state = torch.load(
        BIGRAM_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)

    model.eval()

    return model


# ==========================================
# 5. LOAD BEST GPT MODEL
# ==========================================

def load_gpt():

    if not GPT_PATH.exists():
        raise FileNotFoundError(
            f"GPT checkpoint not found: {GPT_PATH}"
        )

    checkpoint = torch.load(
        GPT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    config = checkpoint["model_config"]

    model = MiniGPT(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        embed_dim=config["embed_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# ==========================================
# 6. CALCULATE PERPLEXITY
# ==========================================

def calculate_perplexity(loss):

    return math.exp(loss)


# ==========================================
# 7. GENERATE TEXT
# ==========================================



@torch.no_grad()
def generate_sample(model, prompt, top_k=10):

    model.eval()

    context = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=DEVICE
    )

    if isinstance(model, MiniGPT):

        generated = model.generate(
            context,
            max_new_tokens=GENERATE_TOKENS,
            temperature=0.8,
            top_k=top_k
        )

    else:

        generated = model.generate(
            context,
            max_new_tokens=GENERATE_TOKENS
        )

    return decode(
        generated[0].cpu().tolist()
    )




# ==========================================
# 8. MAIN EVALUATION
# ==========================================

if __name__ == "__main__":

    print("=" * 60)
    print("MINIGPT - BIGRAM VS GPT EVALUATION")
    print("=" * 60)

    print("\nDevice:", DEVICE)
    print("Vocabulary size:", vocab_size)

    # Create reproducible evaluation batches
    train_batches = create_evaluation_batches(
        "train",
        seed=2026
    )

    val_batches = create_evaluation_batches(
        "val",
        seed=2027
    )

    print("\nEvaluation batches prepared.")

    # Load trained models
    bigram = load_bigram()
    gpt = load_gpt()

    print("Bigram checkpoint loaded.")
    print("Best GPT checkpoint loaded.")

    # Evaluate both models on identical batches
    bigram_train, bigram_train_std = calculate_loss(
        bigram,
        train_batches
    )

    bigram_val, bigram_val_std = calculate_loss(
        bigram,
        val_batches
    )

    gpt_train, gpt_train_std = calculate_loss(
        gpt,
        train_batches
    )

    gpt_val, gpt_val_std = calculate_loss(
        gpt,
        val_batches
    )

    # ======================================
    # 9. DISPLAY PERFORMANCE METRICS
    # ======================================

    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 60)

    print(
        f"{'Metric':<25}"
        f"{'Bigram':>15}"
        f"{'MiniGPT':>15}"
    )

    print("-" * 55)

    print(
        f"{'Training Loss':<25}"
        f"{bigram_train:>15.4f}"
        f"{gpt_train:>15.4f}"
    )

    print(
        f"{'Validation Loss':<25}"
        f"{bigram_val:>15.4f}"
        f"{gpt_val:>15.4f}"
    )

    print(
        f"{'Validation Perplexity':<25}"
        f"{calculate_perplexity(bigram_val):>15.4f}"
        f"{calculate_perplexity(gpt_val):>15.4f}"
    )

    print("\nBATCH LOSS STANDARD DEVIATION")
    print("-" * 55)

    print(
        f"{'Training - Bigram':<25}"
        f"{bigram_train_std:>15.4f}"
    )

    print(
        f"{'Training - MiniGPT':<25}"
        f"{gpt_train_std:>15.4f}"
    )

    print(
        f"{'Validation - Bigram':<25}"
        f"{bigram_val_std:>15.4f}"
    )

    print(
        f"{'Validation - MiniGPT':<25}"
        f"{gpt_val_std:>15.4f}"
    )

    improvement = (
        (bigram_val - gpt_val) / bigram_val
    ) * 100

    print(
        "\nGPT validation loss improvement:",
        round(improvement, 2),
        "%"
    )

    # ======================================
    # 10. GENERATE TEXT FROM BOTH MODELS
    # ======================================

    prompt = "First Citizen:"

    torch.manual_seed(2026)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)

    bigram_text = generate_sample(
        bigram,
        prompt
    )

    torch.manual_seed(2026)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)

    gpt_text = generate_sample(
        gpt,
        prompt
    )

    print("\n" + "=" * 60)
    print("BIGRAM GENERATED TEXT")
    print("=" * 60)

    print(bigram_text)

    print("\n" + "=" * 60)
    print("MINIGPT GENERATED TEXT")
    print("=" * 60)

    print(gpt_text)

    
# ======================================
# 10A. COMPARE TOP-K GENERATION SETTINGS
# ======================================

top_k_settings = [None, 5, 10, 20]

top_k_results = {}

for k in top_k_settings:

    # Reset seed for reproducible comparison
    torch.manual_seed(2026)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(2026)

    generated_text = generate_sample(
        gpt,
        prompt,
        top_k=k
    )

    top_k_results[k] = generated_text

    setting_name = "No Top-K" if k is None else f"Top-K = {k}"

    print("\n" + "=" * 60)
    print(setting_name)
    print("=" * 60)

    print(generated_text)


# Save generation comparison
top_k_path = OUTPUT_DIR / "top_k_comparison.txt"

with open(
    top_k_path,
    "w",
    encoding="utf-8"
) as file:

    file.write("MINIGPT - TOP-K GENERATION COMPARISON\n\n")

    file.write(f"Prompt: {prompt}\n")
    file.write("Temperature: 0.8\n\n")

    for k, generated_text in top_k_results.items():

        setting_name = (
            "No Top-K" if k is None else f"Top-K = {k}"
        )

        file.write("=" * 60 + "\n")
        file.write(setting_name + "\n")
        file.write("=" * 60 + "\n\n")

        file.write(generated_text)
        file.write("\n\n")

    print("\nTop-K comparison saved:", top_k_path)


    # ======================================
    # 11. SAVE COMPARISON RESULTS
    # ======================================

    results_path = OUTPUT_DIR / "model_comparison.txt"

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("MINIGPT MODEL COMPARISON\n\n")

        file.write(
            f"Bigram training loss: {bigram_train:.4f}\n"
        )

        file.write(
            f"GPT training loss: {gpt_train:.4f}\n"
        )

        file.write(
            f"Bigram validation loss: {bigram_val:.4f}\n"
        )

        file.write(
            f"GPT validation loss: {gpt_val:.4f}\n"
        )

        file.write(
            f"Bigram validation perplexity: "
            f"{calculate_perplexity(bigram_val):.4f}\n"
        )

        file.write(
            f"GPT validation perplexity: "
            f"{calculate_perplexity(gpt_val):.4f}\n"
        )

        file.write(
            f"Validation loss improvement: "
            f"{improvement:.2f}%\n\n"
        )

        file.write("BATCH LOSS STANDARD DEVIATION\n\n")

        file.write(
            f"Bigram training loss std: "
            f"{bigram_train_std:.4f}\n"
        )

        file.write(
            f"GPT training loss std: "
            f"{gpt_train_std:.4f}\n"
        )

        file.write(
            f"Bigram validation loss std: "
            f"{bigram_val_std:.4f}\n"
        )

        file.write(
            f"GPT validation loss std: "
            f"{gpt_val_std:.4f}\n\n"
        )

        file.write("BIGRAM GENERATED TEXT\n\n")
        file.write(bigram_text)

        file.write("\n\nMINIGPT GENERATED TEXT\n\n")
        file.write(gpt_text)

    print("\nComparison saved:", results_path)

    print("\nEVALUATION COMPLETED SUCCESSFULLY")
