"""Final-system experiments: 5-fold group CV (M1-M5), cross-lingual transfer (M5 on A/B/C/D), sarcasm ablation (M5 vs
M4), final model choice (mean CV macro-F1 ONLY) with test results, bootstrap 95% CIs and figures.

Training data is English + Hindi only; Bengali is test-only (zero-shot). Every step is resumable (results are cached).
  python src/experiments.py cv        5-fold StratifiedGroupKFold over the training pool of the best config (D if the
                                      YouTube labels exist, else C); M1..M5 per fold -> outputs/final/cv/
  python src/experiments.py full      M5 on every config + M4 on the best config, trained on the full pool (10% group
                                      validation split for early stopping), predicted on every fixed test set
  python src/experiments.py report    choose the final model, CIs, ablation, figures -> outputs/final/results.md/.json
  python src/experiments.py all       the three in order          Self-check: python src/experiments.py --check
Models: M1 TF-IDF+LogReg (class weights); M2 TF-IDF+SMOTE+LogReg; M3 frozen IndicBERT v2 mean-pooled embeddings
+SMOTE+LogReg; M4 fine-tuned IndicBERT v2; M5 SASN (sasn.py). SMOTE only ever sees the training part of a fold.
"""
import glob
import json
import os
import re
import shutil
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import LABELS, POOL_CONFIGS, best_config, report_youtube, test_sets, training_pool, write_preds  # noqa: E402
from preprocess import preprocess  # noqa: E402

OUT, PRED, MODELS_DIR = "outputs/final/", "outputs/final/preds/", "models/"
# CV results are per training pool: C's in cv/ (the model choice is made there), any other pool's in cv_<pool>/,
# so resuming never mixes pools
CV = "outputs/final/cv/"


def cv_dir(cfg):
    return CV if cfg == "C" else f"outputs/final/cv_{cfg}/"
KINDS = ["M1", "M2", "M3", "M4", "M5"]
NAMES = {"M1": "TF-IDF + LogReg (class weights)", "M2": "TF-IDF + SMOTE + LogReg", "M3": "Frozen IndicBERT v2 + SMOTE + LogReg",
         "M4": "Fine-tuned IndicBERT v2 (Round 2 head)", "M5": "SASN: sarcasm-aware stance network (proposed)"}
SEED, K = 42, 5


# ---------------- splits
def folds(pool, k=K, seed=SEED):
    """Group-aware folds: a sentence, its Hindi translation, and comments of one YouTube video never straddle a fold."""
    from sklearn.model_selection import StratifiedGroupKFold
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(pool, pool.stance, pool.group_id))


def inner_val(train, seed=SEED):
    """10% of a training part, by group, for early stopping (never test data)."""
    from sklearn.model_selection import GroupShuffleSplit
    tr, va = next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(train, groups=train.group_id))
    return train.iloc[tr].reset_index(drop=True), train.iloc[va].reset_index(drop=True)


# ---------------- models
def sk_model(kind):
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from baseline import features, model
    lr = LogisticRegression(max_iter=2000, random_state=SEED)  # no class weights: SMOTE balances the classes instead
    if kind == "M1":
        return model("word+char", "LogReg")  # class_weight='balanced'
    if kind == "M2":  # imblearn applies SMOTE in fit() only, i.e. to the fold's training part, never to what it predicts
        return ImbPipeline([("features", features("word+char")), ("smote", SMOTE(random_state=SEED)), ("clf", lr)])
    if kind == "M3":
        return ImbPipeline([("scale", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("clf", lr)])
    raise ValueError(kind)


def sk_probs(m, X):
    order = [list(m.classes_).index(lab) for lab in LABELS]  # sklearn sorts classes; reorder to LABELS
    return m.predict_proba(X)[:, order]


def features_for(kind, df, emb):
    return emb[df.key.values] if kind == "M3" else [preprocess(c) for c in df.comment]


def fit_predict(kind, train, tests, emb=None, save_to=None, log=print, encoder="indicbert", settings=None):
    """Fit on train, return [probs per test df]; M4/M5 early-stop on a 10% group split of train."""
    if kind in ("M1", "M2", "M3"):
        m = sk_model(kind).fit(features_for(kind, train, emb), train.stance)
        if save_to:
            import joblib
            os.makedirs(save_to, exist_ok=True)
            joblib.dump(m, os.path.join(save_to, "model.joblib"))  # pickle written by us, loaded only by us
        return [sk_probs(m, features_for(kind, t, emb)) for t in tests], None
    import sasn
    s = {**sasn.SETTINGS, **(settings or {})}
    tr, va = inner_val(train)
    model, tok, hist = sasn.fit(kind, tr, va, encoder_name=encoder, settings=s, log=log)
    device = next(model.parameters()).device.type
    import torch
    dtype = torch.bfloat16 if s["amp_dtype"] == "bf16" else torch.float16
    out = [sasn.predict(model, sasn.encode(tok, t, s["max_len"]), device, dtype=dtype)[0] for t in tests]
    if save_to:
        save_transformer(model, tok, kind, save_to, hist, encoder, s)
    del model
    import torch
    torch.cuda.empty_cache()
    return out, hist


def save_transformer(model, tok, kind, path, hist, encoder="indicbert", settings=None):
    import torch
    import sasn
    os.makedirs(path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(path, "model.pt"))
    tok.save_pretrained(path)
    (model.net.config if kind == "M4" else model.encoder.config).save_pretrained(path)  # rebuild offline from this config
    json.dump({"kind": kind, "encoder": sasn.model_id(encoder), "labels": LABELS, "settings": settings or sasn.SETTINGS,
               "epochs_log": hist}, open(os.path.join(path, "run_info.json"), "w"), indent=1)


def embeddings(frames):
    """M3 features for every row of every frame, computed once and cached in models/cache/ (git-ignored)."""
    texts = pd.concat(frames).comment.tolist()
    cache = MODELS_DIR + "cache/emb_indicbert.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        if z["texts"].tolist() == texts:
            return z["emb"]
    import sasn
    e = sasn.embed(texts)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, emb=e, texts=np.array(texts))
    return e


# ---------------- metrics
def metrics(df, probs):
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
    pred = [LABELS[i] for i in np.asarray(probs).argmax(1)]
    gold = df.stance.tolist()
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
    by_lang = {l: round(float(f1_score(g.stance, [pred[i] for i in g.index], average="macro", labels=LABELS, zero_division=0)), 4)
               for l, g in df.reset_index(drop=True).groupby("language")}
    return {"n": len(df), "macro_f1": round(float(f1_score(gold, pred, average="macro", labels=LABELS, zero_division=0)), 4),
            "accuracy": round(float(accuracy_score(gold, pred)), 4), "macro_f1_by_language": by_lang,
            "per_class": {lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4), "f1": round(float(f[i]), 4),
                                "support": int(s[i])} for i, lab in enumerate(LABELS)}}


# ---------------- 1. cross-validation
def run_cv(kinds=KINDS):
    report_youtube()
    cfg = best_config()
    pool = training_pool(cfg).assign(key=lambda d: np.arange(len(d)))
    fs = folds(pool)
    cvd = cv_dir(cfg)
    os.makedirs(cvd, exist_ok=True)
    json.dump({"config": cfg, "n": len(pool), "folds": [len(te) for _, te in fs], "families": pool.family.value_counts().to_dict()},
              open(cvd + "pool.json", "w"), indent=1)
    emb = embeddings([pool]) if "M3" in kinds else None
    for tag in kinds:  # a model kind (M1..M5) or a Phase 3b variant tag; every tag uses the same folds
        kind, encoder, settings = spec(tag)
        for k, (tr, te) in enumerate(fs):
            path = f"{cvd}{tag}_fold{k}.json"
            if os.path.exists(path):  # resume: a finished fold is kept, but only if it was made the same way
                done = json.load(open(path))
                assert done["config"] == cfg and done["n"] == len(te) and done.get("settings", settings) == settings, (
                    f"{path} was made with config {done['config']}, {done['n']} held-out rows, settings "
                    f"{done.get('settings')}; now {cfg}, {len(te)}, {settings}: move it away to rerun")
                print(f"== CV {tag} fold {k}: already done (macro-F1 {done['macro_f1']:.3f}), skipped", flush=True)
                continue
            t0 = time.time()
            print(f"== CV {tag} fold {k}: train {len(tr)}, held-out {len(te)}", flush=True)
            (probs,), hist = fit_predict(kind, pool.iloc[tr].reset_index(drop=True), [pool.iloc[te].reset_index(drop=True)], emb,
                                         encoder=encoder, settings=settings)
            res = {"tag": tag, "kind": kind, "encoder": encoder, "settings": settings, "fold": k, "config": cfg,
                   **metrics(pool.iloc[te].reset_index(drop=True), probs), "minutes": round((time.time() - t0) / 60, 2),
                   "epochs_log": hist}
            held = pool.iloc[te]
            oof = pd.DataFrame({"id": held.id.values, "family": held.family.values, "language": held.language.values, "fold": k,
                                "gold": held.stance.values, "pred": [LABELS[i] for i in probs.argmax(1)]})
            oof[["p_favour", "p_against", "p_none"]] = np.round(probs, 5)  # kept for ensembles and class-prior offsets
            oof.to_csv(f"{cvd}{tag}_fold{k}_oof.csv", index=False)
            json.dump(res, open(path, "w"), indent=1)
            print(f"   {tag} fold {k}: macro-F1 {res['macro_f1']:.3f} acc {res['accuracy']:.3f} {res['macro_f1_by_language']} "
                  f"({res['minutes']:.1f} min)", flush=True)


# ---------------- Phase 3b: variants (encoder + settings), same folds; chosen by CV only, never by a test set
VARIANTS = {"M5-muril": ("M5", "google/muril-base-cased", {}),
            "M5-mdeberta": ("M5", "microsoft/mdeberta-v3-base", {"amp_dtype": "bf16"}),  # DeBERTa-v3 overflows in fp16
            # 8 GB GPU: fp16, micro-batch 8 x 4 accumulation, checkpointing, frozen word embeddings (250k x 1024 matrix)
            "M5-xlmrL": ("M5", "xlm-roberta-large", {"lr": 1e-5, "batch": 8, "grad_accum": 4, "grad_ckpt": True,
                                                     "freeze_word_embeddings": True})}
SWEEP = re.compile(r"^(?P<base>.+?)-lr(?P<lr>[0-9.e+-]+?)-ep(?P<ep>\d+)-ls(?P<ls>[0-9.]+)$")


def spec(tag):
    """(kind, encoder, settings overrides) for a model kind, a variant, or a sweep tag '<base>-lr<lr>-ep<n>-ls<s>'."""
    if tag in KINDS:
        return tag, "indicbert", {}
    if tag in VARIANTS:
        return VARIANTS[tag]
    m = SWEEP.match(tag)
    assert m, f"unknown tag {tag}"
    kind, enc, over = spec(m["base"])
    return kind, enc, {**over, "lr": float(m["lr"]), "epochs": int(m["ep"]), "label_smoothing": float(m["ls"])}


def sweep_tag(base, lr, ep, ls):
    return f"{base}-lr{lr:g}-ep{ep}-ls{ls:g}"


def cv_summary(tags=KINDS):
    rows = [json.load(open(p)) for p in sorted(glob.glob(CV + "*_fold[0-9].json"))]
    out = {}
    for tag in tags:
        r = [x for x in rows if x.get("tag", x["kind"]) == tag]
        if len(r) < K:
            continue
        f1 = [x["macro_f1"] for x in r]
        out[tag] = {"name": NAMES.get(tag, f"{NAMES[r[0]['kind']].split(':')[0]}, encoder {r[0].get('encoder')}"),
                    "folds": f1, "macro_f1_mean": round(float(np.mean(f1)), 4),
                     "macro_f1_std": round(float(np.std(f1)), 4),
                     "accuracy_mean": round(float(np.mean([x["accuracy"] for x in r])), 4),
                     "accuracy_std": round(float(np.std([x["accuracy"] for x in r])), 4),
                     "by_language_mean": {l: round(float(np.mean([x["macro_f1_by_language"][l] for x in r])), 4)
                                          for l in r[0]["macro_f1_by_language"]},
                     "by_language_std": {l: round(float(np.std([x["macro_f1_by_language"][l] for x in r])), 4)
                                         for l in r[0]["macro_f1_by_language"]},
                     "per_class_f1_mean": {lab: round(float(np.mean([x["per_class"][lab]["f1"] for x in r])), 4) for lab in LABELS},
                     "minutes_total": round(sum(x["minutes"] for x in r), 1)}
    return out


def sarcasm_oof(tag, sarcastic_ids):
    """Out-of-fold scores of a tag on the sarcastic training rows (pool C, synthetic phenomenon = sarcasm)."""
    from evaluate import macro
    d = oof(tag)
    d = d[d.id.isin(sarcastic_ids)]
    return {"n": len(d), "accuracy": round(float((d.gold == d.pred).mean()), 4), "macro_f1": round(macro(d.gold, d.pred), 4)}


def choose(summary, sarc=None):
    """(chosen tag, rule that decided). Highest mean 5-fold CV macro-F1, with one tie-break: an M5 (sarcasm-aware) variant
    within one standard deviation of the best variant AND at least as accurate on the sarcastic out-of-fold rows is chosen
    instead, because the instructor asked for sarcasm layers. No test set is looked at."""
    if not summary:
        return None, None
    mean = lambda t: summary[t]["macro_f1_mean"]  # noqa: E731
    best = max(summary, key=mean)
    if spec(best)[0] == "M5":
        return best, f"highest mean CV macro-F1 ({best})"
    sarc, sd = sarc or {}, summary[best]["macro_f1_std"]
    ok = [t for t in summary if spec(t)[0] == "M5" and mean(best) - mean(t) <= sd
          and t in sarc and best in sarc and sarc[t]["accuracy"] >= sarc[best]["accuracy"]]
    if ok:
        t = max(ok, key=mean)
        return t, (f"tie-break: {t} ({mean(t):.3f}) is within one std ({sd:.3f}) of the best, {best} ({mean(best):.3f}), "
                   f"and at least as accurate on the sarcastic out-of-fold rows ({sarc[t]['accuracy']:.3f} vs "
                   f"{sarc[best]['accuracy']:.3f})")
    return best, f"highest mean CV macro-F1 ({best}); no M5 variant met the tie-break"


def oof(tag):
    """All out-of-fold predictions of a tag (with probabilities), in pool order of the folds."""
    return pd.concat([pd.read_csv(f"{CV}{tag}_fold{k}_oof.csv", dtype={"gold": str, "pred": str}, keep_default_na=False)
                      for k in range(K)], ignore_index=True)


def per_fold(df, probs):
    """macro-F1 and accuracy per fold -> mean/std, from OOF rows and (possibly adjusted) probabilities."""
    from sklearn.metrics import accuracy_score, f1_score
    pred = np.array(LABELS)[np.asarray(probs).argmax(1)]
    f = [f1_score(df.gold[df.fold == k], pred[df.fold == k], average="macro", labels=LABELS, zero_division=0) for k in range(K)]
    a = [accuracy_score(df.gold[df.fold == k], pred[df.fold == k]) for k in range(K)]
    return {"macro_f1_mean": round(float(np.mean(f)), 4), "macro_f1_std": round(float(np.std(f)), 4),
            "accuracy_mean": round(float(np.mean(a)), 4), "accuracy_std": round(float(np.std(a)), 4), "folds": [round(x, 4) for x in f]}


P_COLS = ["p_favour", "p_against", "p_none"]


def ensemble_cv(tags):
    """Average the OOF probabilities of several tags (same folds, same rows) and score per fold."""
    frames = [oof(t) for t in tags]
    assert all((f.id.values == frames[0].id.values).all() for f in frames), "tags were not run on the same folds"
    return per_fold(frames[0], np.mean([f[P_COLS].values for f in frames], axis=0))


def tune_offsets(probs, gold, grid=np.arange(-1.5, 1.51, 0.05)):
    """Per-class log-probability offsets (None fixed at 0) that maximise macro-F1 on the given rows."""
    from sklearn.metrics import f1_score
    lp, best = np.log(np.clip(probs, 1e-9, 1)), (-1.0, (0.0, 0.0, 0.0))
    for bf in grid:
        for ba in grid:
            pred = np.array(LABELS)[(lp + [bf, ba, 0.0]).argmax(1)]
            f = f1_score(gold, pred, average="macro", labels=LABELS, zero_division=0)
            if f > best[0] + 1e-9:
                best = (f, (round(float(bf), 2), round(float(ba), 2), 0.0))
    return best[1]


def apply_offsets(probs, off):
    z = np.log(np.clip(probs, 1e-9, 1)) + np.asarray(off)
    return np.exp(z) / np.exp(z).sum(1, keepdims=True)


def offsets_cv(tag_or_df):
    """Cross-fitted: offsets tuned on 4 folds' OOF predictions are applied to the 5th, so the gain is not self-tuned."""
    df = oof(tag_or_df) if isinstance(tag_or_df, str) else tag_or_df
    probs = df[P_COLS].values
    adj = probs.copy()
    for k in range(K):
        rest = (df.fold != k).values
        adj[~rest] = apply_offsets(probs[~rest], tune_offsets(probs[rest], df.gold[rest]))
    return {"raw": per_fold(df, probs), "offsets_crossfit": per_fold(df, adj), "offsets_all_folds": tune_offsets(probs, df.gold)}


def run_nested(tag, inner_k=K):
    """Fold-model ensemble, measured with nested CV: for each outer fold, train inner_k models on the inner folds of the
    outer training part and average their probabilities on the outer held-out part (inner_k x K trainings)."""
    kind, encoder, settings = spec(tag)
    pool = training_pool(best_config()).assign(key=lambda d: np.arange(len(d)))
    for k, (tr, te) in enumerate(folds(pool)):
        path = f"{CV}{tag}-foldens_fold{k}_oof.csv"
        if os.path.exists(path):
            continue
        outer_tr, held = pool.iloc[tr].reset_index(drop=True), pool.iloc[te].reset_index(drop=True)
        probs = []
        for j, (itr, _) in enumerate(folds(outer_tr, k=inner_k)):
            print(f"== nested {tag} outer {k} inner {j}", flush=True)
            (p,), _ = fit_predict(kind, outer_tr.iloc[itr].reset_index(drop=True), [held], encoder=encoder, settings=settings)
            probs.append(p)
        p = np.mean(probs, axis=0)
        out = pd.DataFrame({"id": held.id.values, "family": held.family.values, "language": held.language.values, "fold": k,
                            "gold": held.stance.values, "pred": [LABELS[i] for i in p.argmax(1)]})
        out[P_COLS] = np.round(p, 5)
        out.to_csv(path, index=False)
    return per_fold(oof(f"{tag}-foldens"), oof(f"{tag}-foldens")[P_COLS].values)


# ---------------- 2. full-pool training: transfer study + final candidates
def backfill(tag, sets):
    """Predict test sets that appeared after a run (e.g. hi_youtube) with its saved model; runs without a saved model
    stay without them (they are shown as '-', never retrained silently)."""
    if not os.path.isdir(f"{MODELS_DIR}{tag}"):
        print(f"== {tag}: no saved model, {list(sets)} not predicted")
        return
    import torch
    from predict_file import load_final
    predict = load_final(f"{MODELS_DIR}{tag}", device="cuda" if torch.cuda.is_available() else "cpu")
    for name, df in sets.items():
        write_preds(df, predict(df.comment)[0], f"{PRED}{tag}_{name}.csv")
    print(f"== {tag}: predicted {list(sets)} with the saved model (no retraining)")


def run_full(jobs=None):
    report_youtube()
    best = best_config()
    configs = [c for c in POOL_CONFIGS if c != "D" or best == "D"]
    jobs = jobs or [("M5", c) for c in configs] + [("M4", best)]
    tests = test_sets()
    for model_tag, cfg in jobs:  # model_tag: M1..M5 or a variant such as M5-xlmrL
        kind, encoder, settings = spec(model_tag)
        tag = f"{model_tag}_{cfg}"
        missing = [n for n in tests if not os.path.exists(f"{PRED}{tag}_{n}.csv")]
        if not missing:
            print(f"== {tag}: done, skipped")
            continue
        if os.path.exists(f"{PRED}{tag}_run.json"):  # trained before a test set existed: predict it, never retrain
            backfill(tag, {n: tests[n] for n in missing})
            continue
        t0 = time.time()
        pool = training_pool(cfg)
        print(f"== full {tag}: {len(pool)} training rows ({pool.family.value_counts().to_dict()})", flush=True)
        save = f"{MODELS_DIR}{tag}" if cfg == best else None  # keep weights only for final candidates
        probs, hist = fit_predict(kind, pool, list(tests.values()), save_to=save, encoder=encoder, settings=settings)
        for (name, df), p in zip(tests.items(), probs):
            write_preds(df, p, f"{PRED}{tag}_{name}.csv")
        json.dump({"tag": model_tag, "kind": kind, "encoder": encoder, "settings": settings, "config": cfg, "n_train": len(pool),
                   "minutes": round((time.time() - t0) / 60, 2), "epochs_log": hist}, open(f"{PRED}{tag}_run.json", "w"), indent=1)
        print(f"   {tag}: {(time.time() - t0) / 60:.1f} min", flush=True)


def finalize(model_tag, cfg, tests):
    """models/final/ = the chosen model retrained on the full pool of the best configuration, with a model card."""
    kind = spec(model_tag)[0]
    tag = f"{model_tag}_{cfg}"
    if kind in ("M4", "M5"):
        run_full([(model_tag, cfg)])  # skipped if this exact run already exists
    elif not os.path.exists(f"{PRED}{tag}_en_test.csv"):
        pool = training_pool(cfg).assign(key=lambda d: np.arange(len(d)))
        frames = [pool] + [t.assign(key=lambda d, o=o: o + np.arange(len(d))) for t, o in
                           zip(tests.values(), np.cumsum([len(pool)] + [len(t) for t in tests.values()])[:-1])]
        emb = embeddings(frames) if kind == "M3" else None
        probs, _ = fit_predict(kind, pool, frames[1:], emb, save_to=f"{MODELS_DIR}{tag}")
        for (name, df), p in zip(tests.items(), probs):
            write_preds(df, p, f"{PRED}{tag}_{name}.csv")
    src, dst = f"{MODELS_DIR}{tag}", f"{MODELS_DIR}final"
    if os.path.isdir(src):
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(dst):  # empty it instead of deleting it: Windows may hold the folder itself open
            shutil.rmtree(os.path.join(dst, f)) if os.path.isdir(os.path.join(dst, f)) else os.remove(os.path.join(dst, f))
        shutil.copytree(src, dst, dirs_exist_ok=True)
    return tag


# ---------------- 3. report
def test_results(tag, tests):
    from evaluate import score
    out = {}
    for name in tests:
        p = f"{PRED}{tag}_{name}.csv"
        if os.path.exists(p):
            out[name] = score(pd.read_csv(p, dtype=str, keep_default_na=False))
    return out


def sarcasm_subset(tag, name):
    from evaluate import bootstrap_ci, macro
    p = f"{PRED}{tag}_{name}.csv"
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    s = df[df.phenomenon == "sarcasm"]
    return {"n": len(s), "accuracy": round(float((s.gold == s.pred).mean()), 4), "macro_f1": round(macro(s.gold, s.pred), 4),
            "macro_f1_ci95": bootstrap_ci(s.gold, s.pred)} if len(s) else None


def report():
    tests = test_sets()
    summary = cv_summary(KINDS + list(VARIANTS))  # every finished 5-fold variant on pool C
    pool_c = training_pool("C")
    sarcastic = set(pool_c.id[pool_c.sarcasm == "1"])
    sarc = {t: sarcasm_oof(t, sarcastic) for t in summary}
    winner, rule = choose(summary, sarc)
    best = best_config()
    res = {"objective": "train English + Hindi only; test Hindi and Bengali (Bengali zero-shot)", "best_config": best,
           "youtube_used": best == "D", "cv": summary, "cv_sarcasm_oof": sarc,
           "cv_pool": json.load(open(CV + "pool.json")) if os.path.exists(CV + "pool.json") else None,
           "chosen_model": winner, "choice_rule": rule,
           "choice_policy": "candidates: every finished 5-fold CV variant on pool C; highest mean CV macro-F1; tie-break: an "
                            "M5 variant within one std of the best and at least as accurate on the sarcastic out-of-fold "
                            "rows wins. Test sets are never used for the choice. The chosen model is then retrained on the "
                            "full pool of the best configuration (D once the YouTube labels exist, else C)."}
    if winner:
        res["final_tag"] = finalize(winner, best, tests)
        res["final_test"] = test_results(res["final_tag"], tests)
        if "hi_youtube" in tests:  # reported for the paper only; the final model was fixed before any test was scored
            res["youtube_pool_c_vs_d"] = {c: test_results(f"{winner}_{c}", {"hi_youtube": None}).get("hi_youtube")
                                          for c in ("C", "D")}
    res["transfer"] = {c: {n: v["macro_f1"] for n, v in test_results(f"M5_{c}", tests).items()} for c in POOL_CONFIGS}
    res["transfer_ci"] = {c: {n: v["ci95"] for n, v in test_results(f"M5_{c}", tests).items()} for c in POOL_CONFIGS}
    res["transfer"] = {c: v for c, v in res["transfer"].items() if v}
    res["transfer_cols"] = [n for n in tests if any(n in v for v in res["transfer"].values())]  # test-set order
    sarc_sets = [n for n in ("hi_synthetic", "bn_synthetic", "hi_youtube") if n in tests]  # hi_youtube: real sarcasm
    res["ablation_sarcasm"] = {m: {n: sarcasm_subset(f"{m}_{best}", n) for n in sarc_sets}
                               for m in dict.fromkeys(["M4", "M5", winner]) if m}
    res["m4_test"] = {n: v["macro_f1"] for n, v in test_results(f"M4_{best}", tests).items()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(OUT + "results.json", "w"), indent=1)
    figures(res)
    write_md(res)
    update_readme(res)
    if winner:
        model_card(res)
    print(f"wrote {OUT}results.md/.json and figures; chosen model {winner}")
    return res


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cv = res["cv"]
    if cv:
        ks = list(cv)
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for j, (lab, get) in enumerate([("overall", lambda k: (cv[k]["macro_f1_mean"], cv[k]["macro_f1_std"])),
                                        ("English rows", lambda k: (cv[k]["by_language_mean"].get("en", 0), cv[k]["by_language_std"].get("en", 0))),
                                        ("Hindi rows", lambda k: (cv[k]["by_language_mean"].get("hi", 0), cv[k]["by_language_std"].get("hi", 0)))]):
            m, s = zip(*[get(k) for k in ks])
            ax.bar(np.arange(len(ks)) + (j - 1) * 0.27, m, 0.27, yerr=s, capsize=3, label=lab)
        ax.set_xticks(range(len(ks)), [f"{k}\n{cv[k]['name'].split(' (')[0].split(':')[0][:24]}" for k in ks], fontsize=7)
        ax.set_ylabel("macro-F1 (5-fold CV, mean +/- std)")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
        ax.set_title(f"5-fold group cross-validation, training pool {res['best_config']}", loc="left")
        fig.tight_layout()
        fig.savefig(OUT + "fig_cv.png", dpi=150)
        plt.close(fig)
    tr = res["transfer"]
    if tr:
        cols = res["transfer_cols"]
        m = np.array([[tr[c].get(n, np.nan) for n in cols] for c in tr])
        fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2, 0.7 * len(tr) + 1.6))
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, "-" if np.isnan(m[i, j]) else f"{m[i, j]:.2f}", ha="center", va="center",
                        color="white" if m[i, j] > 0.6 else "black")  # "-": that run predates the test set
        ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(tr)), [f"{c}: {'+'.join(POOL_CONFIGS[c])}" for c in tr], fontsize=8)
        ax.set_title("SASN macro-F1: training configuration x test set (bn_* = zero-shot)", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT + "fig_transfer.png", dpi=150)
        plt.close(fig)
    if res.get("final_tag"):
        from sklearn.metrics import confusion_matrix
        sets = [n for n in res["final_test"] if n != "en_test"]
        fig, axes = plt.subplots(2, (len(sets) + 1) // 2, figsize=(3.2 * ((len(sets) + 1) // 2), 6.4))
        for ax, n in zip(axes.flat, sets):
            cm = np.array(res["final_test"][n]["confusion"])
            ax.imshow(cm / cm.sum(1, keepdims=True).clip(min=1), cmap="Blues", vmin=0, vmax=1)
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9)
            ax.set_xticks(range(3), LABELS, fontsize=7)
            ax.set_yticks(range(3), LABELS, fontsize=7)
            ax.set_title(n, fontsize=9)
        for ax in list(axes.flat)[len(sets):]:
            ax.axis("off")
        fig.suptitle(f"Final model {res['final_tag']}: rows = true, columns = predicted", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT + "fig_confusion_final.png", dpi=150)
        plt.close(fig)
    ab = res["ablation_sarcasm"]
    if all(ab[m][n] for m in ab for n in ab[m]):
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        w = 0.8 / len(ab)
        for j, m in enumerate(ab):
            ax.bar(np.arange(len(ab["M5"])) + (j - (len(ab) - 1) / 2) * w, [ab[m][n]["accuracy"] for n in ab[m]], w, label=m)
        ax.set_xticks(range(len(ab["M5"])), [f"{n} sarcasm (n={ab['M5'][n]['n']})" for n in ab["M5"]], fontsize=8)
        ax.set_ylabel("accuracy")
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT + "fig_sarcasm_ablation.png", dpi=150)
        plt.close(fig)


def write_md(res):
    cv = res["cv"]
    L = ["# Final system results (generated by src/experiments.py)", "",
         f"Objective: {res['objective']}. Training pool: configuration {res['best_config']} "
         f"({'with' if res['youtube_used'] else 'without'} the YouTube labels). No Bengali text in any training pool, "
         "validation split, SMOTE step or model selection.", "", "## 5-fold group cross-validation (training pool)", "",
         "| Model | macro-F1 (mean +/- std) | accuracy (mean +/- std) | macro-F1 EN rows | macro-F1 HI rows | "
         "F1 Favour / Against / None | sarcastic OOF rows: accuracy (n) |", "|---|---|---|---|---|---|---|"]
    sarc = res.get("cv_sarcasm_oof", {})
    for k, v in cv.items():
        sa = sarc.get(k)
        L.append(f"| {k} {v['name']} | {v['macro_f1_mean']:.3f} +/- {v['macro_f1_std']:.3f} | {v['accuracy_mean']:.3f} +/- "
                 f"{v['accuracy_std']:.3f} | {v['by_language_mean'].get('en', float('nan')):.3f} | "
                 f"{v['by_language_mean'].get('hi', float('nan')):.3f} | "
                 + " / ".join(f"{v['per_class_f1_mean'][l]:.3f}" for l in LABELS)
                 + (f" | {sa['accuracy']:.3f} ({sa['n']}) |" if sa else " | - |"))
    L += ["", f"Choice policy: {res.get('choice_policy', '')}", "",
          f"**Chosen model: {res['chosen_model']}**. Rule that decided: {res['choice_rule']}.", "", "![cv](fig_cv.png)", ""]
    if res["transfer"]:
        cols = res["transfer_cols"]
        L += ["## Cross-lingual transfer (SASN, trained once per configuration; bn_* are zero-shot)", "",
              "| Config | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for c, v in res["transfer"].items():
            L.append(f"| {c} ({'+'.join(POOL_CONFIGS[c])}) | " + " | ".join(f"{v[n]:.3f}" if n in v else "-" for n in cols) + " |")
        L += ["", "'-': that run was trained before the test set existed and its model was not kept, so it was not predicted."]
        L += ["", "![transfer](fig_transfer.png)", ""]
    if res.get("final_test"):
        L += [f"## Final model {res['final_tag']} on the fixed test sets (95% bootstrap CI, 1,000 resamples)", "",
              "| Test set | n | macro-F1 [95% CI] | accuracy | floor |", "|---|---|---|---|---|"]
        for n, v in res["final_test"].items():
            L.append(f"| {n} | {v['n']} | {v['macro_f1']:.3f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}] | {v['accuracy']:.3f} | {v['floor_macro_f1']:.3f} |")
        L += ["", "![confusion](fig_confusion_final.png)", ""]
    ab = res["ablation_sarcasm"]
    L += ["## Sarcasm ablation: M5 (SASN) vs M4 on the sarcastic rows of the synthetic tests and the YouTube test", "",
          "| Model | Test subset | n | accuracy | macro-F1 [95% CI] |", "|---|---|---|---|---|"]
    for m in ab:
        for n, v in ab[m].items():
            if v:
                L.append(f"| {m} | {n} sarcasm | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} "
                         f"[{v['macro_f1_ci95'][0]:.2f}-{v['macro_f1_ci95'][1]:.2f}] |")
    L += ["", "The sarcastic subsets are small; overlapping intervals mean no established difference.", ""]
    open(OUT + "results.md", "w", encoding="utf-8").write("\n".join(L))


def update_readme(res, path="README.md"):
    """Rewrite the generated results between the FINAL markers of the README (no-op if the markers are absent)."""
    if not os.path.exists(path) or "<!-- FINAL:START -->" not in open(path, encoding="utf-8").read():
        return
    cv = res["cv"]
    L = ["5-fold group cross-validation on training pool C (English + Hindi only), macro-F1 mean +/- std:", "",
         "| Model | macro-F1 | accuracy |", "|---|---|---|"]
    L += [f"| {k}: {v['name']} | {v['macro_f1_mean']:.3f} +/- {v['macro_f1_std']:.3f} | {v['accuracy_mean']:.3f} |"
          for k, v in cv.items()]
    L += ["", f"Chosen: **{res['chosen_model']}** ({res['choice_rule']}). Final model **{res.get('final_tag')}**, evaluated "
          "once on every fixed test set (macro-F1 [95% bootstrap CI]; bn_* = zero-shot Bengali):", "",
          "| Test set | n | macro-F1 [95% CI] | accuracy |", "|---|---|---|---|"]
    L += [f"| {n} | {v['n']} | {v['macro_f1']:.3f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}] | {v['accuracy']:.3f} |"
          for n, v in res.get("final_test", {}).items()]
    text = open(path, encoding="utf-8").read()
    a, b = text.index("<!-- FINAL:START -->"), text.index("<!-- FINAL:END -->")
    open(path, "w", encoding="utf-8").write(text[:a] + "<!-- FINAL:START -->\n" + "\n".join(L) + "\n" + text[b:])


def model_card(res):
    d = f"{MODELS_DIR}final"
    os.makedirs(d, exist_ok=True)
    k = res["chosen_model"]
    L = [f"# Final model: {k} - {res['cv'][k]['name']}", "", f"Trained on configuration {res['best_config']} "
         f"({' + '.join(POOL_CONFIGS[res['best_config']])}): English + Hindi only. Bengali is zero-shot.",
         f"Chosen by {res['choice_rule']}: {res['cv'][k]['macro_f1_mean']:.3f} +/- {res['cv'][k]['macro_f1_std']:.3f}.", "",
         "Input: (claim, preprocessed comment) with claim 'Climate change and global warming is a serious concern.'; "
         "labels Favour / Against / None. Preprocessing: src/preprocess.py preprocess() (NFC, cleaning, demoji).", "",
         "Test macro-F1: " + ", ".join(f"{n} {v['macro_f1']:.3f}" for n, v in res["final_test"].items()), "",
         "Limitations: no test set is official; Indic tests are machine-translated, synthetic (LLM-generated, human-reviewed), "
         "the team pilot, and (when present) one annotator's YouTube labels."]
    open(f"{d}/README.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


def selfcheck():
    import tempfile
    lab = LABELS * 40
    pool = pd.DataFrame({"id": [f"r{i}" for i in range(120)], "comment": [f"{['garmi badh rahi', 'sab hype', 'nice video'][i % 3]} {i}"
                                                                         for i in range(120)],
                         "stance": lab, "language": ["en", "hi"] * 60, "phenomenon": "", "source": "s",
                         "group_id": [f"g{i // 2}" for i in range(120)], "sarcasm": "", "family": "x"}).assign(key=np.arange(120))
    fs = folds(pool)
    assert len(fs) == 5 and sorted(np.concatenate([te for _, te in fs]).tolist()) == list(range(120))
    for tr, te in fs:
        assert not set(pool.group_id.iloc[tr]) & set(pool.group_id.iloc[te])  # a group never straddles train/held-out
    a, b = inner_val(pool)
    assert not set(a.group_id) & set(b.group_id) and 0.05 < len(b) / len(pool) < 0.2
    tr, te = pool.iloc[fs[0][0]].reset_index(drop=True), pool.iloc[fs[0][1]].reset_index(drop=True)
    emb = np.random.default_rng(0).normal(size=(120, 8)) + 3 * np.array([[i % 3] * 8 for i in range(120)])  # clear class signal
    for kind in ("M1", "M2", "M3"):
        (p,), _ = fit_predict(kind, tr, [te], emb)
        m = metrics(te, p)
        assert p.shape == (len(te), 3) and m["macro_f1"] > 0.9 and set(m["macro_f1_by_language"]) == {"en", "hi"}, (kind, m)
    from imblearn.pipeline import Pipeline as ImbPipeline
    assert isinstance(sk_model("M2"), ImbPipeline) and "smote" in sk_model("M3").named_steps
    S = lambda m, sd=0.018: {"macro_f1_mean": m, "macro_f1_std": sd}  # noqa: E731
    acc = lambda a: {"accuracy": a}  # noqa: E731
    assert choose({"M1": S(0.6), "M5": S(0.7)})[0] == "M5" and choose({}) == (None, None)  # best is already an M5
    assert choose({"M5-xlmrL": S(0.80), "M4": S(0.757)})[0] == "M5-xlmrL"  # a variant tag wins on its own merit
    cv4 = {"M4": S(0.757), "M5": S(0.747), "M1": S(0.671)}
    pick, why = choose(cv4, {"M4": acc(0.70), "M5": acc(0.75), "M1": acc(0.5)})
    assert pick == "M5" and why.startswith("tie-break")  # within one std and at least as good on sarcastic rows
    assert choose(cv4, {"M4": acc(0.75), "M5": acc(0.70)})[0] == "M4"  # worse on sarcastic rows
    assert choose({"M4": S(0.757, 0.005), "M5": S(0.747)}, {"M4": acc(0.7), "M5": acc(0.9)})[0] == "M4"  # outside one std
    assert choose(cv4)[0] == "M4"  # no sarcasm scores: plain highest mean
    global PRED
    PRED = tempfile.mkdtemp() + "/"
    df = pd.DataFrame({"id": list("abcd"), "stance": ["Favour", "Against", "None", "Against"], "language": "hi",
                       "phenomenon": ["sarcasm", "sarcasm", "plain", "sarcasm"], "source": "s"})
    write_preds(df, [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6], [0.7, 0.2, 0.1]], f"{PRED}M5_C_hi_synthetic.csv")
    s = sarcasm_subset("M5_C", "hi_synthetic")
    assert s["n"] == 3 and abs(s["accuracy"] - 2 / 3) < 1e-4 and sarcasm_subset("M5_C", "bn_synthetic") is None
    # Phase 3b: tags, sweep parsing, ensembles and cross-fitted offsets on fake OOF files
    assert spec("M5") == ("M5", "indicbert", {}) and spec("M5-muril")[1] == "google/muril-base-cased"
    t = sweep_tag("M5-xlmrL", 1e-5, 6, 0.1)
    assert t == "M5-xlmrL-lr1e-05-ep6-ls0.1" and spec(t)[2]["lr"] == 1e-5 and spec(t)[2]["batch"] == 8
    assert spec(t)[2]["epochs"] == 6 and spec(t)[2]["label_smoothing"] == 0.1
    global CV
    CV = tempfile.mkdtemp() + "/"
    rng = np.random.default_rng(0)
    gold = np.array(LABELS * 100)
    for tag, shift in (("A", 0.0), ("B", 0.0)):
        for k in range(K):
            rows = np.arange(k, 300, K)
            p = rng.dirichlet([1, 1, 1], len(rows)) * 0.5
            p[np.arange(len(rows)), [LABELS.index(g) for g in gold[rows]]] += 0.5  # informative but noisy
            p[:, 1] *= 0.4  # under-predict Against: an offset should help
            p = p / p.sum(1, keepdims=True)
            d = pd.DataFrame({"id": rows.astype(str), "family": "x", "language": "hi", "fold": k, "gold": gold[rows],
                              "pred": np.array(LABELS)[p.argmax(1)]})
            d[P_COLS] = p
            d.to_csv(f"{CV}{tag}_fold{k}_oof.csv", index=False)
    o = offsets_cv("A")
    assert o["offsets_crossfit"]["macro_f1_mean"] > o["raw"]["macro_f1_mean"] and o["offsets_all_folds"][1] > 0, o
    e = ensemble_cv(["A", "B"])
    assert 0 < e["macro_f1_mean"] <= 1 and len(e["folds"]) == K
    np.testing.assert_allclose(apply_offsets(np.array([[0.5, 0.3, 0.2]]), (0, 0, 0)), [[0.5, 0.3, 0.2]], atol=1e-6)
    # resume: finished folds are skipped unchanged, missing ones rerun on the same fold list, a foreign file is refused
    global training_pool, best_config, report_youtube
    toy = pool.drop(columns="key")
    training_pool, best_config, report_youtube = (lambda cfg: toy), (lambda: "C"), (lambda: False)
    CV = tempfile.mkdtemp() + "/"
    run_cv(["M1"])
    first = {k: open(f"{CV}M1_fold{k}.json").read() for k in range(K)}
    for k in (3, 4):
        os.remove(f"{CV}M1_fold{k}.json")
    run_cv(["M1"])
    again = {k: open(f"{CV}M1_fold{k}.json").read() for k in range(K)}
    assert all(again[k] == first[k] for k in range(3))  # untouched
    strip = lambda s: {k: v for k, v in json.loads(s).items() if k != "minutes"}  # noqa: E731
    assert all(strip(again[k]) == strip(first[k]) for k in (3, 4))  # same folds -> same results
    bad = json.loads(first[0])
    bad["config"] = "D"
    json.dump(bad, open(f"{CV}M1_fold0.json", "w"))
    try:
        run_cv(["M1"])
        raise AssertionError("a fold file from another pool was reused")
    except AssertionError as e:
        assert "move it away" in str(e)
    print("experiments.py self-check passed (no network, no GPU)")


if __name__ == "__main__":
    if sys.argv[1:] in ([], ["--check"]):
        selfcheck()
    else:
        cmd = sys.argv[1]
        if cmd in ("cv", "all"):
            run_cv()
        if cmd in ("full", "all"):  # python src/experiments.py full [<tag> <config>], e.g. full M5-xlmrL D (one job)
            run_full([(sys.argv[2], sys.argv[3])] if cmd == "full" and len(sys.argv) == 4 else None)
        if cmd in ("report", "all"):
            report()
        if cmd == "cv3b":  # python src/experiments.py cv3b M5-muril M5-mdeberta ...
            run_cv(sys.argv[2:])
            print(json.dumps(cv_summary(sys.argv[2:]), indent=1))
        if cmd == "nested":  # python src/experiments.py nested <tag>
            print(json.dumps(run_nested(sys.argv[2]), indent=1))
