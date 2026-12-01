"""Architecture diagram of the final model (SASN) -> docs/architecture.png and docs/architecture.svg.

The encoder name is read from outputs/final/results.json (the chosen model), so the figure shows what was trained.
Run: python src/make_architecture.py        Self-check: python src/make_architecture.py --check
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ENCODERS = {"indicbert": "IndicBERT v2", "google/muril-base-cased": "MuRIL", "xlm-roberta-large": "XLM-R large"}
NAVY, TEAL, CORAL, GREY, PANEL = "#1F2A44", "#2A9D8F", "#E76F51", "#8D99AE", "#F1F4F8"


def encoder_name(results="outputs/final/results.json"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from experiments import spec
    tag = json.load(open(results))["chosen_model"] if os.path.exists(results) else "M5"
    return ENCODERS.get(spec(tag)[1], spec(tag)[1])


def box(ax, x, y, w, h, title, sub="", color=NAVY, fill="white", dashed=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=color, lw=1.6, ls="--" if dashed else "-"))
    ax.text(x, y + (0.13 if sub else 0), title, ha="center", va="center", fontsize=10.5, weight="bold", color=color)
    if sub:
        ax.text(x, y - 0.17, sub, ha="center", va="center", fontsize=8.2, color="#333333")


def arrow(ax, a, b, color=GREY):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=color, shrinkA=2, shrinkB=2))


def draw(encoder, path_png, path_svg):
    fig, ax = plt.subplots(figsize=(11, 8.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    W, H = 3.4, 0.62
    x = 2.6
    steps = [(7.9, "Input comment", "Hindi / Bengali / English / Romanised"),
             (6.95, "Preprocessing", "NFC, cleaning, demoji (emoji -> text)"),
             (6.0, "Pair builder", '"<claim> [SEP] <comment>", max 128 tokens'),
             (5.05, f"{encoder} encoder", "multilingual, shared across languages"),
             (4.1, "Pooling", "[CLS] vector  concat  mean over tokens")]
    for y, t, s in steps:
        box(ax, x, y, W, H, t, s)
    for (y1, *_), (y2, *_) in zip(steps, steps[1:]):
        arrow(ax, (x, y1 - H / 2), (x, y2 + H / 2))
    # sarcasm branch, emoji projection, fusion, stance head
    box(ax, 6.6, 4.1, 3.2, 0.95, "Sarcasm branch", "Linear-GELU-Dropout-Linear-GELU\n-> Linear(1) -> sigmoid", color=CORAL)
    box(ax, 6.6, 6.95, 3.2, H, "Emoji features", "count, laughing, eye-roll/smirk, angry, sad", color=TEAL)
    box(ax, 6.6, 5.85, 3.2, H, "Emoji projection", "Linear(5 -> 16)", color=TEAL)
    box(ax, x, 2.75, W, H, "Fusion", "concat(pooled, sarcasm hidden, emoji projection)")
    box(ax, x, 1.75, W, H, "Stance head", "Linear-GELU-Dropout-Linear(3)")
    box(ax, x, 0.75, W, H, "Favour / Against / None", "softmax over the 3 stances", color=TEAL, fill=PANEL)
    box(ax, 6.6, 2.75, 3.2, H, "Sarcasm probability", "auxiliary output", color=CORAL, fill=PANEL)
    arrow(ax, (x + W / 2, 4.1), (6.6 - 1.6, 4.1), CORAL)
    arrow(ax, (x + W / 2, 6.95), (6.6 - 1.6, 6.95), TEAL)
    arrow(ax, (6.6, 6.95 - H / 2), (6.6, 5.85 + H / 2), TEAL)
    arrow(ax, (6.6 - 1.6, 5.85), (x + W / 2 - 0.1, 2.75 + H / 2), TEAL)
    arrow(ax, (6.6 - 1.6, 3.85), (x + W / 2, 2.75), CORAL)
    arrow(ax, (6.6, 4.1 - 0.475), (6.6, 2.75 + H / 2), CORAL)
    arrow(ax, (x, 4.1 - H / 2), (x, 2.75 + H / 2))
    arrow(ax, (x, 2.75 - H / 2), (x, 1.75 + H / 2))
    arrow(ax, (x, 1.75 - H / 2), (x, 0.75 + H / 2))
    # training-only box
    ax.add_patch(FancyBboxPatch((8.55, 0.4), 2.3, 7.85, boxstyle="round,pad=0.02,rounding_size=0.1", fc="none", ec=GREY,
                                lw=1.4, ls="--"))
    ax.text(9.7, 7.95, "Training only", ha="center", fontsize=11, weight="bold", color=GREY)
    from data import youtube_available
    yt = "synthetic, labelled\nYouTube comments)." if youtube_available() else "synthetic; YouTube\nonce labelled)."
    notes = [("Data", f"English (GWStance +\nSemEval) + Hindi\n(NLLB translations,\n{yt}\nNo Bengali text."),
             ("Loss", "class-weighted CE\n(stance) + 0.5 x BCE\n(sarcasm), masked to\nrows with a\nsarcasm label"),
             ("Selection", "5-fold group CV\n(StratifiedGroupKFold,\nseed 42); early\nstopping on 10%\nof each fold"),
             ("Baselines", "TF-IDF + LogReg;\nSMOTE + LogReg on\nTF-IDF (M2) and on\nfrozen embeddings\n(M3)")]
    for i, (t, s) in enumerate(notes):
        y = 7.2 - i * 1.75
        ax.text(9.7, y, t, ha="center", fontsize=9.5, weight="bold", color=NAVY)
        ax.text(9.7, y - 0.7, s, ha="center", va="center", fontsize=8, color="#333333")
    ax.set_title("Sarcasm-aware stance network (SASN): Hindi/Bengali stance toward the climate claim", fontsize=12,
                 loc="left", color=NAVY)
    fig.tight_layout()
    for p in (path_png, path_svg):
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        fig.savefig(p, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if "--check" in sys.argv:
        import tempfile
        d = tempfile.mkdtemp()
        draw("Test", os.path.join(d, "a.png"), os.path.join(d, "a.svg"))
        assert os.path.getsize(os.path.join(d, "a.png")) > 20000 and "<svg" in open(os.path.join(d, "a.svg")).read(2000)
        assert ENCODERS["xlm-roberta-large"] == "XLM-R large"
        print("make_architecture.py self-check passed")
    else:
        enc = encoder_name()
        draw(enc, "docs/architecture.png", "docs/architecture.svg")
        print(f"wrote docs/architecture.png and docs/architecture.svg (encoder: {enc})")
