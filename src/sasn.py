"""Transformer models of the final system: M4 (fine-tuned IndicBERT v2, Round 2 head) and M5, the proposed
Sarcasm-Aware Stance Network (SASN); plus frozen mean-pooled embeddings for M3. One training loop serves M4 and M5.

M5: shared encoder -> pooled = [CLS] concat mean pooling
    sarcasm branch: Linear -> GELU -> Dropout -> Linear -> GELU (= sarcasm hidden layer) -> Linear(1) -> sigmoid
    emoji features (preprocess.emoji_vector) -> Linear projection
    stance head: concat(pooled, sarcasm hidden, emoji projection) -> Linear -> GELU -> Dropout -> Linear(3)
    loss = class-weighted CE(stance) + 0.5 * BCE(sarcasm), the BCE masked to rows that carry a sarcasm label
Fine-tuned transformers use class weights, not SMOTE: SMOTE interpolates feature vectors and cannot create text
(or token sequences), so it is only used where the features are fixed vectors (TF-IDF, frozen embeddings: M2, M3).
Self-check (tiny random BERT, no network, no GPU): python src/sasn.py --check
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CLAIM, LABELS  # noqa: E402
from preprocess import EMOJI_FEATURES, emoji_vector, preprocess  # noqa: E402
from train_transformer import LABEL2ID, MODELS, class_weights, macro_f1, set_seed  # noqa: E402

SARCASM_WEIGHT = 0.5
SETTINGS = {"lr": 2e-5, "batch": 16, "max_len": 128, "epochs": 5, "warmup": 0.1, "weight_decay": 0.01, "patience": 2, "seed": 42,
            # Phase 3b options; these defaults reproduce the M4/M5 runs exactly
            "label_smoothing": 0.0, "grad_accum": 1, "grad_ckpt": False, "freeze_word_embeddings": False, "amp_dtype": "fp16"}


def model_id(encoder_name):
    return MODELS.get(encoder_name, encoder_name)  # short names (indicbert, muril) or any Hugging Face model id


def build(kind, encoder_name="indicbert", config=None):
    """kind 'M4' or 'M5'. config= a transformers config builds a random-weight model (self-check, no download)."""
    import torch.nn as nn
    from transformers import AutoModel, AutoModelForSequenceClassification

    class Plain(nn.Module):  # M4: the Round 2 model (AutoModelForSequenceClassification head)
        def __init__(self):
            super().__init__()
            if config is not None:
                config.num_labels = 3  # a bare config defaults to 2 labels
            self.net = (AutoModelForSequenceClassification.from_config(config) if config is not None else
                        AutoModelForSequenceClassification.from_pretrained(model_id(encoder_name), num_labels=3))

        def forward(self, input_ids, attention_mask, emoji, token_type_ids=None):
            return self.net(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits, None

    class SASN(nn.Module):  # M5
        def __init__(self, drop=0.1):
            super().__init__()
            self.encoder = AutoModel.from_config(config) if config is not None else AutoModel.from_pretrained(model_id(encoder_name))
            h = self.encoder.config.hidden_size
            self.sarcasm = nn.Sequential(nn.Linear(2 * h, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 64), nn.GELU())
            self.sarcasm_out = nn.Linear(64, 1)
            self.emoji = nn.Linear(len(EMOJI_FEATURES), 16)
            self.head = nn.Sequential(nn.Linear(2 * h + 64 + 16, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 3))

        def forward(self, input_ids, attention_mask, emoji, token_type_ids=None):
            import torch
            hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(hs.dtype)
            pooled = torch.cat([hs[:, 0], (hs * m).sum(1) / m.sum(1).clamp(min=1)], -1)
            s = self.sarcasm(pooled)
            return self.head(torch.cat([pooled, s, self.emoji(emoji)], -1)), self.sarcasm_out(s).squeeze(-1)

    return {"M4": Plain, "M5": SASN}[kind]()


def loss_fn(logits, sarc_logit, y, sarc, sarc_mask, weights, label_smoothing=0.0):
    """Class-weighted CE on stance + 0.5 * BCE on sarcasm over the rows that have a sarcasm label (mask)."""
    import torch.nn.functional as F
    loss = F.cross_entropy(logits.float(), y, weight=weights, label_smoothing=label_smoothing)
    if sarc_logit is not None and sarc_mask.any():
        loss = loss + SARCASM_WEIGHT * F.binary_cross_entropy_with_logits(sarc_logit.float()[sarc_mask], sarc[sarc_mask])
    return loss


def encode(tok, df, max_len):
    """Tensors for (claim, preprocessed comment) pairs + emoji features + sarcasm targets/mask."""
    import torch
    enc = tok([CLAIM] * len(df), [preprocess(c) for c in df.comment], truncation="only_second", max_length=max_len,
              padding="max_length", return_tensors="pt")
    enc["emoji"] = torch.tensor([emoji_vector(c) for c in df.comment], dtype=torch.float)
    sar = df["sarcasm"] if "sarcasm" in df else np.full(len(df), "")
    enc["sarc"] = torch.tensor([1.0 if s == "1" else 0.0 for s in sar])
    enc["sarc_mask"] = torch.tensor([s in ("0", "1") for s in sar])
    return enc


MODEL_KEYS = ("input_ids", "attention_mask", "emoji", "token_type_ids")


def predict(model, enc, device, batch=64, dtype=None):
    """(stance probabilities (n, 3), sarcasm probabilities (n,) or None)."""
    import torch
    model.eval()
    ps, ss = [], []
    with torch.no_grad():
        for i in range(0, enc["input_ids"].shape[0], batch):
            b = {k: enc[k][i:i + batch].to(device) for k in MODEL_KEYS if k in enc}
            with torch.autocast(device_type=device, dtype=dtype or torch.float16, enabled=device == "cuda"):
                logits, sl = model(**b)
            ps.append(torch.softmax(logits.float(), -1).cpu())
            if sl is not None:
                ss.append(torch.sigmoid(sl.float()).cpu())
    return torch.cat(ps).numpy(), (torch.cat(ss).numpy() if ss else None)


def fit(kind, train, val, encoder_name="indicbert", tok=None, config=None, settings=SETTINGS, device=None, log=print):
    """Fine-tune on train, keep the epoch with the best macro-F1 on val (early stopping, patience 2).
    Returns (model with the best weights, tokenizer, per-epoch log)."""
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    s = settings
    set_seed(s["seed"])
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    s = {**SETTINGS, **s}  # older settings dicts lack the Phase 3b keys
    tok = tok or AutoTokenizer.from_pretrained(model_id(encoder_name))
    model = build(kind, encoder_name, config).to(device)
    enc = model.net if kind == "M4" else model.encoder
    if s["grad_ckpt"]:
        enc.gradient_checkpointing_enable()
    if s["freeze_word_embeddings"]:  # shortcut: saves optimizer memory on large-vocabulary encoders (XLM-R large on 8 GB)
        enc.get_input_embeddings().weight.requires_grad = False
    tr, va = encode(tok, train, s["max_len"]), encode(tok, val, s["max_len"])
    y = torch.tensor(train.stance.map(LABEL2ID).values)
    weights = torch.tensor(class_weights(y.numpy()), dtype=torch.float, device=device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s["lr"], weight_decay=s["weight_decay"])
    per_step = s["batch"] * s["grad_accum"]
    steps = s["epochs"] * ((len(train) + per_step - 1) // per_step)
    sched = get_linear_schedule_with_warmup(opt, int(s["warmup"] * steps), steps)
    amp = device == "cuda"
    dtype = torch.bfloat16 if s["amp_dtype"] == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)  # bf16 needs no loss scaling
    best, best_state, hist, bad, t0 = -1.0, None, [], 0, time.time()
    for ep in range(1, s["epochs"] + 1):
        model.train()
        order = torch.randperm(len(train))
        starts = list(range(0, len(train), s["batch"]))
        for n, i in enumerate(starts, 1):
            idx = order[i:i + s["batch"]]
            b = {k: tr[k][idx].to(device) for k in MODEL_KEYS if k in tr}
            with torch.autocast(device_type=device, dtype=dtype, enabled=amp):
                logits, sl = model(**b)
            loss = loss_fn(logits, sl, y[idx].to(device), tr["sarc"][idx].to(device), tr["sarc_mask"][idx].to(device), weights,
                           s["label_smoothing"]) / s["grad_accum"]
            scaler.scale(loss).backward()
            if n % s["grad_accum"] == 0 or n == len(starts):  # one optimizer step per grad_accum micro-batches
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad()
        f1 = macro_f1(val.stance, predict(model, va, device, dtype=dtype)[0])
        hist.append({"epoch": ep, "val_macro_f1": round(f1, 4), "minutes": round((time.time() - t0) / 60, 2)})
        log(f"    {kind} epoch {ep}: val macro-F1 {f1:.3f} ({(time.time() - t0) / 60:.1f} min)")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= s["patience"]:
                break
    model.load_state_dict(best_state)
    return model, tok, hist


def embed(texts, encoder_name="indicbert", device=None, batch=64, max_len=128, tok=None, encoder=None):
    """M3 features: frozen encoder, mean-pooled last hidden state of the preprocessed comment (no fine-tuning)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = tok or AutoTokenizer.from_pretrained(model_id(encoder_name))
    enc_model = (encoder or AutoModel.from_pretrained(model_id(encoder_name))).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            e = tok([preprocess(t) for t in texts[i:i + batch]], truncation=True, max_length=max_len, padding=True,
                    return_tensors="pt")
            e = {k: v.to(device) for k, v in e.items()}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                h = enc_model(**e).last_hidden_state.float()
            m = e["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu())
    return torch.cat(out).numpy()


def selfcheck():
    import pandas as pd
    import torch
    from transformers import BertConfig

    class Tok:  # stand-in tokenizer: hashes characters into a 50-token vocabulary (no download)
        def __call__(self, a, b=None, max_length=16, return_tensors="pt", **kw):
            texts = [f"{x} {y}" for x, y in zip(a, b)] if b is not None else list(a)
            ids = [[2] + [3 + ord(c) % 47 for c in t][: max_length - 1] for t in texts]
            ids = [r + [0] * (max_length - len(r)) for r in ids]
            t = torch.tensor(ids)
            return {"input_ids": t, "attention_mask": (t != 0).long(), "token_type_ids": torch.zeros_like(t)}

    cfg = BertConfig(vocab_size=50, hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64)
    df = pd.DataFrame({"comment": ["garmi bahut hai 😢", "sab hype hai 🙄😂", "video achha hai", "हाँ हाँ बहुत warming 😂"] * 6,
                       "stance": LABELS * 8, "sarcasm": ["", "1", "0", ""] * 6})
    enc = encode(Tok(), df, 16)
    assert enc["sarc_mask"].tolist()[:4] == [False, True, True, False] and enc["emoji"].shape == (24, len(EMOJI_FEATURES))
    m5 = build("M5", config=cfg)
    logits, sl = m5(enc["input_ids"][:4], enc["attention_mask"][:4], enc["emoji"][:4], enc["token_type_ids"][:4])
    assert logits.shape == (4, 3) and sl.shape == (4,)
    w = torch.ones(3)
    y = torch.tensor([0, 1, 2, 0])
    masked = loss_fn(logits, sl, y, enc["sarc"][:4], torch.zeros(4, dtype=torch.bool), w)
    import torch.nn.functional as F
    assert torch.isclose(masked, F.cross_entropy(logits, y, weight=w))  # no sarcasm label -> pure stance loss
    assert loss_fn(logits, sl, y, enc["sarc"][:4], enc["sarc_mask"][:4], w) > masked - 1e9
    small = dict(SETTINGS, epochs=2, batch=8, max_len=16)
    for kind in ("M5", "M4"):
        model, _, hist = fit(kind, df, df, tok=Tok(), config=cfg, settings=small, device="cpu", log=lambda *a: None)
        p, sp = predict(model, encode(Tok(), df, 16), "cpu")
        assert p.shape == (24, 3) and np.allclose(p.sum(1), 1, atol=1e-4) and 1 <= len(hist) <= 2
        assert (sp is None) == (kind == "M4")
    from transformers import AutoModel
    e = embed(list(df.comment[:5]), tok=Tok(), encoder=AutoModel.from_config(cfg), device="cpu", max_len=16)
    assert e.shape == (5, 32)
    print("sasn.py self-check passed (tiny random BERT, no network, CPU)")


if __name__ == "__main__":
    selfcheck()
