import html
import sys
from pathlib import Path
from textwrap import dedent

import streamlit as st
import torch

# -----------------------------------------------------------------------------
# 1. PROJECT PATHS AND DEVICE
# -----------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
CHECKPOINT_PATH = ROOT / "outputs" / "checkpoints" / "best_gpt_model.pth"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------------------------------------------------------
# 2. IMPORT THE PROJECT MODEL
# -----------------------------------------------------------------------------

from tokenizer import encode, decode  # noqa: E402
from gpt_model import MiniGPT  # noqa: E402

# -----------------------------------------------------------------------------
# 3. PAGE CONFIGURATION
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="MiniGPT | AI Writing Lab",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# 4. CUSTOM STYLING
#    textwrap.dedent is intentional: it prevents indented HTML from being
#    interpreted as a Markdown code block by st.markdown().
# -----------------------------------------------------------------------------

st.markdown(
    dedent(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

        :root {
            --bg: #080D18;
            --panel: #101827;
            --panel-2: #131F31;
            --border: rgba(148, 163, 184, 0.16);
            --text: #E8EEF8;
            --muted: #91A0B6;
            --accent: #8B9CFF;
            --accent-2: #54D6C8;
        }

        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(ellipse at 78% 0%, rgba(91, 99, 210, 0.17), transparent 34%),
                radial-gradient(ellipse at 15% 28%, rgba(48, 184, 178, 0.08), transparent 32%),
                var(--bg);
            color: var(--text);
        }

        [data-testid="stHeader"] {
            background: rgba(8, 13, 24, 0.72);
        }

        .block-container {
            max-width: 1360px;
            padding-top: 2.2rem;
            padding-bottom: 3.5rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0D1727 0%, #0A1220 100%);
            border-right: 1px solid var(--border);
        }

        [data-testid="stSidebar"] * {
            color: #DCE5F2;
        }

        [data-testid="stSidebar"] hr {
            border-color: var(--border);
        }

        h1, h2, h3, p, label {
            color: var(--text);
        }

        h1, h2, h3 {
            font-family: 'Manrope', sans-serif;
            letter-spacing: -0.035em;
        }

        .brand-mark {
            display: flex;
            align-items: center;
            gap: 10px;
            margin: 5px 0 4px 0;
            font-family: 'Manrope', sans-serif;
            font-size: 23px;
            font-weight: 800;
            letter-spacing: -0.04em;
            color: #F4F7FF;
        }

        .brand-icon {
            display: inline-flex;
            width: 36px;
            height: 36px;
            align-items: center;
            justify-content: center;
            border-radius: 12px;
            color: #0B1220;
            background: linear-gradient(135deg, #A9B4FF, #61DCCB);
            box-shadow: 0 7px 24px rgba(112, 146, 255, 0.22);
            font-size: 20px;
        }

        .brand-subtitle {
            margin: 0 0 20px 46px;
            color: #8292AA;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.19em;
            text-transform: uppercase;
        }

        .sidebar-label {
            margin: 18px 0 8px 0;
            color: #8393AC;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.16em;
            text-transform: uppercase;
        }

        .sidebar-item {
            padding: 9px 11px;
            margin: 5px 0;
            border: 1px solid rgba(148, 163, 184, 0.08);
            border-radius: 10px;
            background: rgba(148, 163, 184, 0.055);
            color: #DCE5F2;
            font-size: 13px;
        }

        .sidebar-item.active {
            border-color: rgba(139, 156, 255, 0.30);
            background: rgba(139, 156, 255, 0.11);
            color: #C9D1FF;
        }

        .sidebar-note {
            color: #8292AA;
            font-size: 12px;
            line-height: 1.65;
        }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 38px 42px;
            border: 1px solid rgba(166, 180, 255, 0.20);
            border-radius: 24px;
            background:
                radial-gradient(circle at 86% 18%, rgba(139, 156, 255, 0.27), transparent 28%),
                radial-gradient(circle at 72% 100%, rgba(84, 214, 200, 0.15), transparent 32%),
                linear-gradient(120deg, #17243A 0%, #111C30 52%, #17233A 100%);
            box-shadow: 0 22px 70px rgba(0, 0, 0, 0.20);
        }

        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 11px;
            margin-bottom: 19px;
            border: 1px solid rgba(174, 187, 255, 0.25);
            border-radius: 999px;
            background: rgba(139, 156, 255, 0.10);
            color: #C5CEFF;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.15em;
            text-transform: uppercase;
        }

        .hero-title {
            max-width: 760px;
            margin: 0;
            color: #F7F8FF;
            font-family: 'Manrope', sans-serif;
            font-size: clamp(34px, 4.5vw, 52px);
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.055em;
        }

        .hero-title span {
            color: #AEB9FF;
        }

        .hero-description {
            max-width: 690px;
            margin-top: 15px;
            color: #AAB8CC;
            font-size: 14px;
            line-height: 1.8;
        }

        .hero-foot {
            display: flex;
            flex-wrap: wrap;
            gap: 9px;
            margin-top: 24px;
        }

        .hero-chip {
            padding: 7px 11px;
            border: 1px solid rgba(199, 211, 232, 0.15);
            border-radius: 8px;
            background: rgba(255, 255, 255, 0.045);
            color: #D1D9E8;
            font-size: 11px;
        }

        .section-eyebrow {
            margin-bottom: 5px;
            color: #8F9DB3;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.17em;
            text-transform: uppercase;
        }

        .section-title {
            margin: 0;
            color: #F0F4FC;
            font-family: 'Manrope', sans-serif;
            font-size: 21px;
            font-weight: 750;
            letter-spacing: -0.035em;
        }

        .section-copy {
            margin-top: 5px;
            color: #8E9CB1;
            font-size: 12px;
            line-height: 1.6;
        }

        .metric-card {
            min-height: 105px;
            padding: 17px 18px;
            border: 1px solid var(--border);
            border-radius: 15px;
            background: linear-gradient(145deg, rgba(20, 31, 49, 0.96), rgba(14, 24, 39, 0.96));
            box-shadow: 0 10px 28px rgba(0, 0, 0, 0.10);
        }

        .metric-label {
            color: #8E9CB1;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }

        .metric-value {
            margin-top: 9px;
            color: #F0F4FC;
            font-family: 'Manrope', sans-serif;
            font-size: 25px;
            font-weight: 800;
            letter-spacing: -0.04em;
        }

        .metric-hint {
            margin-top: 2px;
            color: #7F8EA4;
            font-size: 11px;
        }

        .panel {
            padding: 22px 23px;
            border: 1px solid var(--border);
            border-radius: 18px;
            background: linear-gradient(155deg, rgba(19, 30, 48, 0.98), rgba(14, 23, 37, 0.98));
            box-shadow: 0 16px 42px rgba(0, 0, 0, 0.13);
        }

        .stTextArea textarea {
            min-height: 180px;
            border: 1px solid rgba(148, 163, 184, 0.24) !important;
            border-radius: 12px !important;
            background: #0A1322 !important;
            color: #EAF0FA !important;
            font-size: 14px !important;
            line-height: 1.7 !important;
        }

        .stTextArea textarea:focus {
            border-color: #899BFF !important;
            box-shadow: 0 0 0 1px rgba(137, 155, 255, 0.30) !important;
        }

        .stTextArea label, .stSlider label {
            color: #DCE5F2 !important;
            font-weight: 600 !important;
            font-size: 12px !important;
        }

        [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {
            color: #C7D2E5 !important;
        }

        .stSlider [data-baseweb="slider"] > div {
            color: #9AA8FF;
        }

        .stButton button, .stFormSubmitButton button {
            min-height: 44px;
            border: 1px solid rgba(178, 188, 255, 0.30) !important;
            border-radius: 11px !important;
            background: linear-gradient(100deg, #7889F4, #6879E8) !important;
            color: #FFFFFF !important;
            font-weight: 700 !important;
            transition: all 0.18s ease;
        }

        .stButton button:hover, .stFormSubmitButton button:hover {
            border-color: rgba(199, 207, 255, 0.55) !important;
            background: linear-gradient(100deg, #8998FF, #7485F4) !important;
            box-shadow: 0 7px 24px rgba(112, 130, 255, 0.20);
        }

        .stDownloadButton button {
            min-height: 40px;
            border: 1px solid rgba(148, 163, 184, 0.24) !important;
            border-radius: 10px !important;
            background: #17243A !important;
            color: #DCE5F2 !important;
        }

        .output-shell {
            padding: 21px 23px;
            border: 1px solid rgba(84, 214, 200, 0.22);
            border-left: 3px solid #54D6C8;
            border-radius: 15px;
            background: linear-gradient(145deg, rgba(16, 31, 43, 0.98), rgba(12, 24, 36, 0.98));
        }

        .output-meta {
            margin-bottom: 13px;
            color: #7EDCCF;
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 0.15em;
            text-transform: uppercase;
        }

        .output-text {
            color: #E5EDF7;
            font-size: 14px;
            line-height: 1.9;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
        }

        .empty-state {
            padding: 31px 20px;
            border: 1px dashed rgba(148, 163, 184, 0.24);
            border-radius: 15px;
            background: rgba(16, 27, 43, 0.55);
            text-align: center;
        }

        .empty-icon {
            margin-bottom: 9px;
            color: #99A8FF;
            font-size: 27px;
        }

        .empty-title {
            color: #DCE5F2;
            font-family: 'Manrope', sans-serif;
            font-size: 15px;
            font-weight: 700;
        }

        .empty-copy {
            margin-top: 5px;
            color: #8292AA;
            font-size: 12px;
        }

        .footer {
            padding-top: 23px;
            border-top: 1px solid var(--border);
            color: #74839A;
            font-size: 11px;
            text-align: center;
            line-height: 1.8;
        }

        [data-testid="stAlert"] {
            border-radius: 12px;
        }

        #MainMenu, footer {
            visibility: hidden;
        }
        </style>
        """
    ),
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 5. LOAD THE TRAINED CHECKPOINT
# -----------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["model_config"]

    model = MiniGPT(
        vocab_size=config["vocab_size"],
        block_size=config["block_size"],
        embed_dim=config["embed_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, config

# -----------------------------------------------------------------------------
# 6. SESSION STATE
# -----------------------------------------------------------------------------

if "generated_text" not in st.session_state:
    st.session_state.generated_text = ""

if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""

# -----------------------------------------------------------------------------
# 7. SIDEBAR
# -----------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        dedent(
            """
            <div class="brand-mark"><span class="brand-icon">✦</span> MiniGPT</div>
            <div class="brand-subtitle">AI writing lab</div>
            <div class="sidebar-item active">✧ &nbsp; Text generation</div>
            <div class="sidebar-label">Model profile</div>
            <div class="sidebar-item">Architecture &nbsp; · &nbsp; Decoder-only Transformer</div>
            <div class="sidebar-item">Dataset &nbsp; · &nbsp; Tiny Shakespeare</div>
            <div class="sidebar-item">Vocabulary &nbsp; · &nbsp; 65 characters</div>
            <div class="sidebar-label">Runtime</div>
            """
        ),
        unsafe_allow_html=True,
    )

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        st.markdown(
            f'<div class="sidebar-item">● &nbsp; GPU ready<br><span style="color:#91A0B6;font-size:11px;">{html.escape(gpu_name)}</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="sidebar-item">● &nbsp; CPU mode</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="sidebar-note">A small character-level language model built and trained from scratch with PyTorch.</div>',
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# 8. HERO
# -----------------------------------------------------------------------------

st.markdown(
    dedent(
        """
        <div class="hero">
            <div class="hero-kicker">✦ &nbsp; Experimental language model</div>
            <h1 class="hero-title">A little language model.<br><span>A world of words.</span></h1>
            <div class="hero-description">
                Meet MiniGPT — a character-level Transformer trained on the Tiny Shakespeare dataset.
                Give it a line to begin with and explore the text it learns to create.
            </div>
            <div class="hero-foot">
                <span class="hero-chip">PyTorch</span>
                <span class="hero-chip">Decoder-only Transformer</span>
                <span class="hero-chip">Trained from scratch</span>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

st.write("")

# -----------------------------------------------------------------------------
# 9. MODEL SUMMARY CARDS
# -----------------------------------------------------------------------------

metric_columns = st.columns(4)
metrics = [
    ("Parameters", "429K", "Trainable weights"),
    ("Attention heads", "4", "Parallel attention heads"),
    ("Transformer blocks", "2", "Decoder blocks"),
    ("Context window", "128", "Characters per context"),
]

for column, (label, value, hint) in zip(metric_columns, metrics):
    with column:
        st.markdown(
            dedent(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-hint">{hint}</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

st.write("")
st.write("")

# -----------------------------------------------------------------------------
# 10. GENERATION WORKSPACE
# -----------------------------------------------------------------------------

st.markdown(
    '<div class="section-eyebrow">Workspace</div><div class="section-title">Create something new</div><div class="section-copy">Set a starting line and tune how MiniGPT continues it.</div>',
    unsafe_allow_html=True,
)
st.write("")

with st.form("generation_form"):
    prompt_column, settings_column = st.columns([1.55, 0.85], gap="large")

    with prompt_column:
        st.markdown("**Your opening line**")
        prompt = st.text_area(
            "Prompt",
            value="First Citizen:",
            height=190,
            placeholder="Start with a character, a sentence, or a phrase...",
            label_visibility="collapsed",
        )
        st.caption("MiniGPT uses character-level input. Use characters present in the Tiny Shakespeare vocabulary.")

    with settings_column:
        st.markdown("**Generation controls**")
        max_tokens = st.slider(
            "New characters",
            min_value=50,
            max_value=800,
            value=300,
            step=50,
            help="How many new characters the model should generate.",
        )
        temperature = st.slider(
            "Temperature",
            min_value=0.3,
            max_value=1.5,
            value=0.8,
            step=0.1,
            help="Lower values make sampling more focused; higher values increase variation.",
        )
        st.markdown(
            '<div class="sidebar-note">Lower temperature → more focused<br>Higher temperature → more varied</div>',
            unsafe_allow_html=True,
        )

    generate_clicked = st.form_submit_button(
        "✦  Generate with MiniGPT",
        use_container_width=True,
        type="primary",
    )

# -----------------------------------------------------------------------------
# 11. GENERATION ACTION
# -----------------------------------------------------------------------------

if generate_clicked:
    if not prompt.strip():
        st.warning("Enter a starting line before generating text.")
    elif not CHECKPOINT_PATH.exists():
        st.error(
            "The trained checkpoint was not found. Expected file: "
            "outputs/checkpoints/best_gpt_model.pth"
        )
    else:
        try:
            # Validate characters before loading the model.
            prompt_ids = encode(prompt)

            with st.spinner("MiniGPT is composing a continuation..."):
                model, config = load_model(str(CHECKPOINT_PATH), DEVICE)

                context = torch.tensor(
                    [prompt_ids],
                    dtype=torch.long,
                    device=DEVICE,
                )

                
            with torch.inference_mode():
                generated_ids = model.generate(
                    context,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_k=10
                )


                generated_text = decode(generated_ids[0].cpu().tolist())

            st.session_state.generated_text = generated_text
            st.session_state.last_prompt = prompt

        except ValueError as error:
            st.error(f"Prompt could not be processed: {error}")
        except Exception as error:
            st.error(f"Generation failed: {error}")

# -----------------------------------------------------------------------------
# 12. OUTPUT AREA
# -----------------------------------------------------------------------------

st.write("")
st.write("")

st.markdown(
    '<div class="section-eyebrow">Output</div><div class="section-title">Your generated passage</div><div class="section-copy">The continuation produced by your locally trained MiniGPT checkpoint.</div>',
    unsafe_allow_html=True,
)
st.write("")

if st.session_state.generated_text:
    generated_text = st.session_state.generated_text
    new_character_count = max(0, len(generated_text) - len(st.session_state.last_prompt))

    st.markdown(
        dedent(
            f"""
            <div class="output-shell">
                <div class="output-meta">● &nbsp; Generation complete &nbsp; · &nbsp; {new_character_count} new characters</div>
                <div class="output-text">{html.escape(generated_text)}</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    download_column, clear_column, spacer_column = st.columns([1.1, 0.8, 3.1])

    with download_column:
        st.download_button(
            "↓  Download passage",
            data=generated_text,
            file_name="minigpt_generated_text.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with clear_column:
        if st.button("Clear result", use_container_width=True):
            st.session_state.generated_text = ""
            st.session_state.last_prompt = ""
            st.rerun()
else:
    st.markdown(
        dedent(
            """
            <div class="empty-state">
                <div class="empty-icon">✧</div>
                <div class="empty-title">Your next passage starts here</div>
                <div class="empty-copy">Enter an opening line above and select Generate with MiniGPT.</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# 13. FOOTER
# -----------------------------------------------------------------------------

st.write("")
st.write("")
st.markdown(
    dedent(
        """
        <div class="footer">
            <strong style="color:#AAB8CC;">MINIGPT</strong> &nbsp; · &nbsp; AI Writing Lab<br>
            Built from scratch with PyTorch, causal self-attention and the Tiny Shakespeare dataset.<br>
            An experimental language model — not a general-purpose conversational assistant.
        </div>
        """
    ),
    unsafe_allow_html=True,
)
