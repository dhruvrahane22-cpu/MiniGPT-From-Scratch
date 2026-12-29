# MiniGPT – From Scratch

A character-level language model built from scratch using PyTorch, inspired by Andrej Karpathy's tutorial *Let's build GPT: from scratch, in code, spelled out.*

## Project Overview

MiniGPT is a small decoder-only Transformer language model trained on the Tiny Shakespeare dataset. It learns character-level patterns from Shakespeare's text and generates new Shakespeare-style passages based on a user-provided text prompt.

This project demonstrates the implementation of a GPT-style architecture, including tokenisation, causal self-attention, multi-head attention, feed-forward networks, training, evaluation and text generation.

**Note:** MiniGPT is an experimental text-generation model, not a general-purpose conversational chatbot.

## Application Preview

![MiniGPT Streamlit Application](assets/minigpt_app.png)

## Features

- Character-level tokenisation
- Bigram baseline model
- Decoder-only Transformer architecture
- Causal self-attention
- Multi-head attention
- Positional embeddings
- Feed-forward network with GELU activation
- Residual connections and layer normalisation
- Training and validation loss tracking
- Bigram versus MiniGPT evaluation
- Perplexity calculation
- Temperature-based sampling
- Top-K sampling
- Interactive Streamlit application
- GPU support through PyTorch when available

## Model Architecture

| Component | Configuration |
|---|---:|
| Architecture | Decoder-only Transformer |
| Vocabulary size | 65 characters |
| Embedding dimension | 128 |
| Attention heads | 4 |
| Transformer layers | 2 |
| Context length | 128 |
| Dropout | 0.1 |
| Trainable parameters | 429,121 |

### Architecture Flow Diagram

```mermaid
flowchart TD
    A["Tiny Shakespeare Dataset"]
    B["Character-Level Tokenizer"]
    C["Token IDs"]
    D["Token Embeddings"]
    E["Positional Embeddings"]
    F["Combined Embeddings"]
    G["Transformer Block 1"]
    H["Transformer Block 2"]
    I["Final Layer Normalization"]
    J["Linear Output Layer"]
    K["Next-Character Logits"]
    L["Temperature + Top-K Sampling"]
    M["Generated Next Character"]
    N["Decoded Shakespeare-Style Text"]

    A --> B --> C
    C --> D
    C --> E
    D --> F
    E --> F
    F --> G --> H --> I --> J --> K --> L --> M --> N
```

### Architecture Explanation

1. **Dataset:** The model learns from the Tiny Shakespeare text dataset.
2. **Character-level Tokenizer:** Converts each unique character into an integer ID.
3. **Token Embeddings:** Converts token IDs into numerical vectors.
4. **Positional Embeddings:** Adds information about the position of each character.
5. **Transformer Blocks:** Two decoder-only Transformer blocks process the input sequence.
6. **Causal Multi-Head Self-Attention:** Allows each position to attend to previous characters without accessing future characters.
7. **Feed-Forward Network:** Processes the attention output using fully connected layers and GELU activation.
8. **Output Layer:** Produces scores for all possible next characters.
9. **Text Generation:** Temperature and Top-K sampling control the selection of the next character.
10. **Decoding:** Converts generated character IDs back into readable text.

## Dataset

**Tiny Shakespeare**

The model is trained on Shakespeare's text using character-level tokenisation. Each unique character is assigned an integer ID.

The model learns to predict the next character from the preceding context.

## Project Structure

```text
MiniGPT-From-Scratch/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── raw/
│       └── input.txt
│
├── src/
│   ├── tokenizer.py
│   ├── data_loader.py
│   ├── bigram_model.py
│   ├── gpt_model.py
│   ├── train_gpt.py
│   ├── evaluate_models.py
│   ├── self_attention_demo.py
│   ├── multi_head_attention_demo.py
│   └── transformer_block_demo.py
│
├── notebooks/
├── tests/
│
└── outputs/
    ├── checkpoints/
    ├── figures/
    ├── generated_text.txt
    ├── model_comparison.txt
    ├── top_k_comparison.txt
    └── training_history.csv
```

## Installation

Clone the repository:

```bash
git clone https://github.com/dhruvrahane22-cpu/MiniGPT-From-Scratch.git
cd MiniGPT-From-Scratch
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

Place the Tiny Shakespeare dataset at:

```text
data/raw/input.txt
```

The tokenizer reads this file to construct the character vocabulary.

## Training

Train the MiniGPT model:

```bash
python .\src\train_gpt.py
```

The training script saves model checkpoints, training history, a loss graph and generated text in the outputs directory.

## Evaluation

Compare the Bigram baseline and MiniGPT:

```bash
python .\src\evaluate_models.py
```

The evaluation reports training loss, validation loss, validation perplexity and batch-loss variation.

It also generates samples from both models and compares Top-K generation settings.

## Running the Streamlit Application

Start the application:

```bash
streamlit run .\app.py
```

Open the local URL displayed in the terminal, normally:

```text
http://localhost:8501
```

Enter a text prompt and generate a Shakespeare-style continuation.

## Model Results

The following results are from the latest recorded evaluation:

| Metric | Bigram | MiniGPT |
|---|---:|---:|
| Training Loss | 2.4551 | 1.3874 |
| Validation Loss | 2.4851 | 1.6036 |
| Validation Perplexity | 12.0023 | 4.9709 |

MiniGPT achieved approximately **35.47% lower validation loss** than the Bigram baseline in this evaluation.

The models were trained using different iteration counts, so this comparison represents their current trained configurations rather than a controlled architecture-only experiment.

## Text Generation

MiniGPT supports:

- Temperature sampling
- Top-K sampling

The current demonstration configuration uses:

```python
temperature = 0.8
top_k = 10
```

Top-K sampling restricts the next-character selection to the highest-scoring candidates.

## Limitations

- Character-level rather than word-level tokenisation.
- Trained on a relatively narrow Shakespeare dataset.
- Generated passages may contain spelling and grammatical errors.
- Not designed for factual question answering or general conversation.
- Generation quality depends on the prompt and sampling settings.

## Technologies Used

- Python
- PyTorch
- Streamlit
- NumPy
- Matplotlib
- CUDA (when available)

## Acknowledgement

This project was inspired by Andrej Karpathy's educational tutorial:

*Let's build GPT: from scratch, in code, spelled out.*

The implementation is a learning project built to understand the components of a small GPT-style language model.

## Author

**Dhruva Rahane**

GitHub: https://github.com/dhruvrahane22-cpu
Project: https://github.com/dhruvrahane22-cpu/MiniGPT-From-Scratch