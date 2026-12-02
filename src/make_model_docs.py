"""Final model configuration and model card -> configs/final_model.json and docs/MODEL_CARD.md.

Every value is copied from code or saved files, never typed: settings from experiments.spec / sasn.SETTINGS, the
run from models/M5-xlmrL_D/run_info.json and outputs/final/preds/M5-xlmrL_D_run.json, head layer sizes read off an
SASN module built from the saved encoder config, the validation split recomputed with experiments.inner_val, and
metrics from outputs/final/results.json. Run: python src/make_model_docs.py      Self-check: --check
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FINAL_TAG, MODEL_DIR = "M5-xlmrL_D", "models/M5-xlmrL_D"
MODEL_URL = "https://drive.google.com/drive/folders/1OO5c3fUtgazUIDcv93FlabehMjsvXi_7?usp=sharing"
MODEL_SUBFOLDER = "final_D/models/M5-xlmrL_D/"
MODEL_LINK_TEXT = f"{MODEL_URL} (Google Drive, view-only; the model is in the subfolder {MODEL_SUBFOLDER})"


def head_layers(config):
    """Linear layers of the SASN head (everything outside the encoder), as (name, in, out)."""
    import copy
    import torch.nn as nn
    import sasn
    cfg = copy.deepcopy(config)
    cfg.num_hidden_layers = 1  # head shapes depend only on hidden_size; one layer keeps this cheap
    m = sasn.build("M5", config=cfg)
    head = [(n, mod) for n, mod in m.named_modules() if not n.startswith("encoder")]
    head_layers.dropout = sorted({mod.p for _, mod in head if isinstance(mod, nn.Dropout)})
    return [(n, mod.in_features, mod.out_features) for n, mod in head if isinstance(mod, nn.Linear)]


def build_config():
    import numpy as np
    from transformers import AutoConfig
    import sasn
    from data import LABELS, POOL_CONFIGS, training_pool
    from experiments import inner_val, spec
    from preprocess import EMOJI_FEATURES
    from train_transformer import LABEL2ID, class_weights
    info = json.load(open(f"{MODEL_DIR}/run_info.json"))
    run = json.load(open(f"outputs/final/preds/{FINAL_TAG}_run.json"))
    kind, encoder, over = spec(run["tag"])
    pool = training_pool(run["config"])
    tr, va = inner_val(pool)
    best = max(run["epochs_log"], key=lambda e: e["val_macro_f1"])
    enc_cfg = AutoConfig.from_pretrained(MODEL_DIR)
    counts = lambda d: {l: int((d.stance == l).sum()) for l in LABELS}  # noqa: E731
    return {
        "model": FINAL_TAG, "architecture": "SASN (sarcasm-aware stance network), src/sasn.py", "kind": kind,
        "encoder": info["encoder"], "encoder_hidden_size": enc_cfg.hidden_size, "encoder_layers": enc_cfg.num_hidden_layers,
        "pooling": "[CLS] vector concatenated with the attention-masked token mean",
        "head_linear_layers": [{"name": n, "in": i, "out": o} for n, i, o in head_layers(enc_cfg)],
        "emoji_features": EMOJI_FEATURES, "head_dropout": head_layers.dropout,
        "loss": {"stance": "class-weighted cross-entropy", "sarcasm": "binary cross-entropy, masked to rows with a sarcasm label",
                 "sarcasm_weight": sasn.SARCASM_WEIGHT, "label_smoothing": info["settings"]["label_smoothing"],
                 "class_weights": dict(zip(LABELS, np.round(class_weights(tr.stance.map(LABEL2ID).values), 4).tolist()))},
        "input": "(claim, comment) pair; claim = 'Climate change and global warming is a serious concern.'",
        "preprocessing": "src/preprocess.py preprocess(): NFC, HTML entities, demoji (emoji -> text), URLs/@mentions/"
                         "timestamps removed, 3+ repeated characters -> 2, whitespace",
        "training": {**info["settings"], "settings_source": f"experiments.spec('{run['tag']}') = {over}",
                     "optimizer": "AdamW, linear warmup/decay", "hardware": "Google Colab T4", "minutes": run["minutes"]},
        "training_pool": {"config": run["config"], "families": POOL_CONFIGS[run["config"]], "rows": len(pool),
                          "rows_by_family": pool.family.value_counts().to_dict(), "languages": pool.language.value_counts().to_dict()},
        "early_stopping_split": {"method": "experiments.inner_val: 10% of the pool by group (GroupShuffleSplit, seed 42)",
                                 "train_rows": len(tr), "val_rows": len(va), "val_class_counts": counts(va)},
        "label_mapping": LABEL2ID,
        "chosen_epoch": best["epoch"], "chosen_epoch_val_macro_f1": best["val_macro_f1"], "epochs_log": run["epochs_log"],
        "selection": "chosen among all variants by 5-fold CV macro-F1 on pool C before any test set was scored",
        "weights": {"file": f"{MODEL_DIR}/model.pt", "download": MODEL_LINK_TEXT},
    }


def model_card(cfg, res):
    ft, cv = res["final_test"], res["cv"][res["chosen_model"]]
    rows = "\n".join(f"| {n}{' (zero-shot)' if n.startswith('bn_') else ''} | {v['n']} | {v['macro_f1']:.3f} "
                     f"[{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}] | {v['accuracy']:.3f} |" for n, v in ft.items())
    p = cfg["training_pool"]
    return f"""# Model card: {cfg['model']}

**What it is.** A sarcasm-aware stance network (SASN) on `{cfg['encoder']}` that labels a comment's stance toward
*"Climate change and global warming is a serious concern."* as **Favour**, **Against** or **None**. Trained on English +
Hindi only; **Bengali is zero-shot cross-lingual transfer**. Full configuration: [`configs/final_model.json`](../configs/final_model.json).

**Intended use.** Research and teaching (CSET346 NLP, Bennett University, group 25): classifying Hindi and Bengali
social-media comments about climate change. Not for decisions about people, moderation or any commercial use.

**Training data.** Pool {p['config']} ({p['rows']:,} rows: {', '.join(f'{k} {v:,}' for k, v in p['rows_by_family'].items())}):
English GWStance + SemEval-2016 (human-labelled), NLLB-200 Hindi translations, Gemini-generated Hindi comments
(LLM-generated), and Hindi YouTube comments labelled by one annotator. No Bengali text.

**Training.** {cfg['training']['hardware']}, {cfg['training']['minutes']} min; lr {cfg['training']['lr']:g}, micro-batch
{cfg['training']['batch']} x {cfg['training']['grad_accum']} accumulation, up to {cfg['training']['epochs']} epochs,
seed {cfg['training']['seed']}; early stopping on a {cfg['early_stopping_split']['val_rows']}-row group validation split;
chosen epoch {cfg['chosen_epoch']} (validation macro-F1 {cfg['chosen_epoch_val_macro_f1']:.3f}).

**Metrics.** 5-fold group CV on pool C (model choice): macro-F1 {cv['macro_f1_mean']:.3f} +/- {cv['macro_f1_std']:.3f}.
Fixed test sets, evaluated once (95% bootstrap CI):

| Test set | n | macro-F1 [95% CI] | accuracy |
|---|---|---|---|
{rows}

**Limitations.** No test set is an independent, multi-annotator sample of real comments; hi_youtube (real comments) is small,
from one annotator, and scores far lower than the proxy sets. Sarcasm and the rare Against class are the main errors.
Single training seed.

**Licence.** Research and non-commercial use only: the training data includes NLLB-200 output (CC-BY-NC-4.0) and
GWStance text (no licence file).

**Get the model.** {MODEL_LINK_TEXT}. Download the folder `M5-xlmrL_D` and put it at `models/M5-xlmrL_D/` (files:
`model.pt`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `run_info.json`).

**Run it.**
```bash
python src/predict_file.py --input input.csv --out output_25.csv --model-dir models/M5-xlmrL_D
python deploy/run_local.py      # web app + API with a public link (uses models/final/, else models/M5-xlmrL_D/)
```
"""


def main():
    cfg = build_config()
    os.makedirs("configs", exist_ok=True)
    json.dump(cfg, open("configs/final_model.json", "w", encoding="utf-8"), indent=1)
    res = json.load(open("outputs/final/results.json", encoding="utf-8"))
    assert res["final_tag"] == FINAL_TAG, res["final_tag"]
    open("docs/MODEL_CARD.md", "w", encoding="utf-8").write(model_card(cfg, res))
    print(f"wrote configs/final_model.json and docs/MODEL_CARD.md; head layers {[(n, i, o) for n, i, o in head_layers_cache(cfg)]}")


def head_layers_cache(cfg):
    return [(d["name"], d["in"], d["out"]) for d in cfg["head_linear_layers"]]


def selfcheck():
    from transformers import BertConfig
    layers = head_layers(BertConfig(vocab_size=50, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64))
    names = {n: (i, o) for n, i, o in layers}
    assert names["sarcasm.0"] == (64, 256) and names["sarcasm_out"] == (64, 1) and names["emoji"] == (5, 16)
    assert names["head.0"] == (64 + 64 + 16, 256) and names["head.3"] == (256, 3)  # pooled 2h + sarcasm 64 + emoji 16
    assert "drive.google.com" in MODEL_LINK_TEXT and MODEL_SUBFOLDER in MODEL_LINK_TEXT
    print("make_model_docs.py self-check passed (tiny random config, no model files)")


if __name__ == "__main__":
    selfcheck() if "--check" in sys.argv else main()
