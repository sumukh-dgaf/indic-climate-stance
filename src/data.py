"""Schema-tolerant loader + validation gate. Self-check: python src/data.py"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import script_id  # noqa: E402

LABELS = ["Favour", "Against", "None"]  # fixed order = label ids 0,1,2 everywhere
CLAIM = "Climate change and global warming is a serious concern."

# spelling variants -> canonical label. Numeric / 'positive' / 'negative' are NOT guessed: pass label_map= for those.
CANON = {
    "favour": "Favour", "favor": "Favour", "favourable": "Favour", "support": "Favour", "supports": "Favour", "agree": "Favour",
    "against": "Against", "oppose": "Against", "opposes": "Against", "deny": "Against", "denial": "Against", "disagree": "Against",
    "none": "None", "neutral": "None", "no stance": "None", "unrelated": "None",
}
# column-name candidates, in priority order, compared case-insensitively
TEXT_COLS = ["comment", "text", "tweet", "sentence", "content", "body", "post", "message"]
LABEL_COLS = ["stance", "label", "labels", "class", "predicted label"]
ID_COLS = ["id", "comment_id", "tweet_id", "index"]


def _sniff(columns, candidates, what):
    lower = {c.strip().lower(): c for c in columns}
    for name in candidates:
        if name in lower:
            return lower[name]
    raise ValueError(f"cannot find a {what} column among {list(columns)}; tried {candidates}")


def load(path, need_label=True, default_source=None, on_blank="raise", label_map=None):
    """Return DataFrame[id, comment, stance, language, source, ...]. Raises on unmapped labels, never silently drops.

    on_blank='drop' removes rows whose label cell is empty (e.g. annotator ties) and keeps them in df.attrs['dropped_blank'].
    """
    # gotcha 1: the literal string "None" is a class label; default read_csv turns it into NaN and deletes a class
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = pd.DataFrame(index=raw.index)
    text_col = _sniff(raw.columns, TEXT_COLS, "text")
    df["comment"] = raw[text_col]
    try:
        df["id"] = raw[_sniff(raw.columns, ID_COLS, "id")]
    except ValueError:
        df["id"] = [f"row{i}" for i in range(len(raw))]  # unlabeled/test files may have no id column
    extra = [c for c in raw.columns if c not in (text_col,) and c.strip().lower() not in LABEL_COLS + ID_COLS]
    for c in extra:
        df[c] = raw[c]

    if need_label:
        label_col = _sniff(raw.columns, LABEL_COLS, "label")
        mapping = {**CANON, **{k.lower(): v for k, v in (label_map or {}).items()}}
        stripped = raw[label_col].str.strip()
        blank = stripped == ""
        if blank.any() and on_blank == "raise":
            raise ValueError(f"{path}: {blank.sum()} rows have an empty label (pass on_blank='drop' to remove them explicitly)")
        mapped = stripped.str.lower().map(mapping)
        bad = sorted(set(stripped[~blank & mapped.isna()]))
        if bad:
            raise ValueError(f"{path}: unmapped label values {bad}; known: {sorted(mapping)}")
        df["stance"] = mapped
        if blank.any():
            df.attrs["dropped_blank"] = df[blank].drop(columns="stance")
            df = df[~blank]

    # 'agreement' mixes numbers (GWStance, 8-annotator vote) with the string 'gold' (SemEval published label)
    if "agreement" in df.columns:
        gold = df["agreement"].str.strip().str.lower() == "gold"
        df["label_source"] = np.where(gold, "published_gold", "majority_vote_8")
        df["agreement"] = pd.to_numeric(df["agreement"].where(~gold, ""), errors="coerce")
    if "source" not in df.columns:
        df["source"] = default_source or os.path.basename(path)
    if "language" not in df.columns:
        df["language"] = df["comment"].map(script_id)  # script-based guess, not a language-ID model
    return df.reset_index(drop=True)


def validate(df, name="dataset", labelled=True):
    """Fail loudly before training on a broken file. Prints the per-source class distribution."""
    problems = []
    if labelled:
        if df["stance"].isna().any() or (df["stance"].astype(str).str.strip() == "").any():
            problems.append("empty/NaN labels")
        extra = set(df["stance"].dropna()) - set(LABELS)
        if extra:
            problems.append(f"labels outside {LABELS}: {sorted(extra)}")
    if (df["comment"].astype(str).str.strip() == "").any():
        problems.append("empty comments")
    dups = int(df["comment"].duplicated().sum())
    if dups:
        problems.append(f"{dups} duplicate comments")
    if (df["source"].astype(str).str.strip() == "").any() or df["source"].isna().any():
        problems.append("rows with empty source")
    if problems:
        raise ValueError(f"VALIDATION FAILED for {name}: " + "; ".join(problems))
    if labelled:
        print(f"[validate] {name}: {len(df)} rows OK; class distribution per source:")
        print(pd.crosstab(df["source"], df["stance"]).reindex(columns=LABELS, fill_value=0).to_string())
    return df


def load_english(path="data/english_stance_merged.csv", ties_out="data/gwstance_ambiguous_ties.csv"):
    """User-supplied GWStance+SemEval file. Blank-stance rows are annotator ties: written to ties_out and dropped."""
    df = load(path, on_blank="drop")
    ties = df.attrs.get("dropped_blank")
    if ties is not None and len(ties):
        ties.to_csv(ties_out, index=False)
        print(f"[data] {len(ties)} tie rows (no annotator majority) dropped -> {ties_out}; {len(df)} labelled rows kept")
    return validate(df, os.path.basename(path))


# ---------------- Round 2: named training configurations and fixed evaluation sets (shared by baseline + transformers)
ENG = "data/splits/english_{}.csv"             # make_splits.py (git-ignored)
TRANSLATED = "data/translated/{}_{}.csv"       # translate.py: (hi|bn, split) (git-ignored)
SYNTHETIC = "data/synthetic/indic_synthetic_v1.csv"
SYN_STATS = "data/synthetic/generation_stats.json"
PILOT = "data/pilot_indic_stance.csv"
CONFIGS = {"A_english": ["english"], "B_translated": ["english", "translated"],
           "C_full": ["english", "translated", "synthetic"]}
EVAL_SETS = ["english_test", "translated_hi_test", "translated_bn_test", "synthetic_test", "pilot"]
STD_COLS = ["id", "comment", "stance", "language", "phenomenon", "source"]


def synthetic_complete():
    """True only when generate_synthetic.py finished generation, judging, filtering and splitting (stats flag)."""
    import json
    return os.path.exists(SYNTHETIC) and os.path.exists(SYN_STATS) and json.load(open(SYN_STATS, encoding="utf-8")).get("complete") is True


def synthetic_verified():
    if not synthetic_complete():
        return "no complete synthetic data"
    s = pd.read_csv(SYNTHETIC, dtype=str, keep_default_na=False)
    return "yes" if (s[s.split == "test"].human_verified == "yes").all() else "labels not yet human-verified"


def _std(df, name, **fill):
    df = df.copy()
    for col, val in fill.items():
        if col not in df.columns:
            df[col] = val
    bad = set(df.stance) - set(LABELS)
    assert not bad, f"{name}: labels outside {LABELS}: {bad}"
    return df[STD_COLS].reset_index(drop=True)


def _read(path, **fill):
    return _std(pd.read_csv(path, dtype=str, keep_default_na=False), path, **fill)  # "None" is a label, never NaN


def load_part(kind, split):
    """One data family for one split, or None if its file does not exist yet."""
    if kind == "english":
        paths = [(ENG.format(split), {"language": "en"})]
    elif kind == "translated":
        paths = [(TRANSLATED.format(lang, split), {"language": lang}) for lang in ("hi", "bn")]
    elif kind == "synthetic":
        if not synthetic_complete():  # never train or evaluate on a partial generation
            return None
        df = pd.read_csv(SYNTHETIC, dtype=str, keep_default_na=False)
        return _std(df[df.split == split], SYNTHETIC)
    else:
        raise ValueError(kind)
    parts = [_read(p, phenomenon="", **f) for p, f in paths if os.path.exists(p)]
    return pd.concat(parts, ignore_index=True) if len(parts) == len(paths) else None


def config_data(config, split, strict=True):
    """Concatenate every data family of a configuration for one split. strict=False (smoke) skips missing files."""
    parts = []
    for kind in CONFIGS[config]:
        d = load_part(kind, split)
        if d is None:
            if strict:
                raise FileNotFoundError(f"config {config} needs '{kind}' {split} data; run the script that builds it")
            print(f"[data] WARNING: '{kind}' {split} data missing, skipped (smoke mode)")
            continue
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def eval_sets():
    """Every evaluation set that exists, by name. Missing ones are reported, never silently dropped."""
    out = {}
    syn = load_part("synthetic", "test")
    found = {"english_test": load_part("english", "test"), "synthetic_test": syn,
             "pilot": _read(PILOT, source="team-authored pilot (synthetic, dev only)") if os.path.exists(PILOT) else None}
    for lang in ("hi", "bn"):
        p = TRANSLATED.format(lang, "test")
        found[f"translated_{lang}_test"] = _read(p, phenomenon="", language=lang) if os.path.exists(p) else None
    for name in EVAL_SETS:
        if found[name] is None:
            print(f"[data] WARNING: evaluation set {name} not found, not predicted")
        else:
            out[name] = found[name]
    return out


def write_preds(df, probs, path):
    """Per-example predictions: id, gold, pred, p_favour, p_against, p_none, language, phenomenon, source."""
    probs = np.asarray(probs)
    assert probs.shape == (len(df), 3)
    out = pd.DataFrame({"id": df["id"].values, "gold": df["stance"].values,
                        "pred": [LABELS[i] for i in probs.argmax(1)],
                        "p_favour": probs[:, 0].round(5), "p_against": probs[:, 1].round(5), "p_none": probs[:, 2].round(5),
                        "language": df["language"].values, "phenomenon": df["phenomenon"].values, "source": df["source"].values})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
    return out


# ---------------- Final system (instructor's objective): train on English + Hindi only, test on Hindi AND Bengali.
# No Bengali text may enter a training pool, a validation split, SMOTE, cross-validation or model selection.
YOUTUBE = "data/youtube/youtube_hindi_stance.csv"  # appears once Sumukh's labels are merged (src/merge_labels.py)
POOL_CONFIGS = {"A": ["EN"], "B": ["EN", "HI-TR"], "C": ["EN", "HI-TR", "HI-SYN"], "D": ["EN", "HI-TR", "HI-SYN", "HI-YT"]}
POOL_COLS = STD_COLS + ["group_id", "sarcasm", "family"]  # sarcasm "1"/"0", or "" = no sarcasm label (masked)


def youtube_available():
    return os.path.exists(YOUTUBE)


def best_config():
    """D (with the labelled YouTube comments) once they exist, else C."""
    return "D" if youtube_available() else "C"


def load_youtube():
    """(train part, held-out test) of the labelled YouTube comments, or (None, None). The test is ~1/5 of the comments,
    whole videos only (StratifiedGroupKFold by video_id, seed 42), so no test video is seen in training."""
    if not youtube_available():
        return None, None
    from sklearn.model_selection import StratifiedGroupKFold
    yt = pd.read_csv(YOUTUBE, dtype=str, keep_default_na=False)
    yt = pd.DataFrame({"id": yt.id, "comment": yt.text, "stance": yt.stance, "language": "hi",
                       "phenomenon": yt.sarcastic.map({"yes": "sarcasm", "no": ""}),  # real sarcasm, for the sarcasm analysis
                       "source": "YouTube comment (human-labelled, single annotator)", "group_id": yt.video_id,
                       "sarcasm": yt.sarcastic.map({"yes": "1", "no": "0"}), "family": "HI-YT"})
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(yt, yt.stance, yt.group_id))
    return yt.iloc[tr].reset_index(drop=True), yt.iloc[te].reset_index(drop=True)


def _family(name):
    """One training family, train+val splits (cross-validation makes its own validation folds)."""
    if name == "EN":
        df = pd.concat([_read(ENG.format(s), language="en", phenomenon="").assign(group_id=lambda d: d.id)
                        for s in ("train", "val")])
        df["sarcasm"] = ""
    elif name == "HI-TR":
        raw = pd.concat([pd.read_csv(TRANSLATED.format("hi", s), dtype=str, keep_default_na=False) for s in ("train", "val")])
        df = _std(raw.assign(phenomenon=""), "HI-TR").assign(group_id=raw.source_id.values, sarcasm="")  # = English id
    elif name == "HI-SYN":
        assert synthetic_complete(), "synthetic data incomplete"
        s = pd.read_csv(SYNTHETIC, dtype=str, keep_default_na=False)
        s = s[(s.language == "hi") & s.split.isin(["train", "val"])]
        df = _std(s, "HI-SYN").assign(group_id=s.id.values, sarcasm=(s.phenomenon == "sarcasm").map({True: "1", False: "0"}).values)
    elif name == "HI-YT":
        df = load_youtube()[0]
        assert df is not None, f"{YOUTUBE} not found: configuration D needs the labelled YouTube comments"
    else:
        raise ValueError(name)
    return df.assign(family=name)[POOL_COLS].reset_index(drop=True)


def assert_no_bengali(df, what="training pool"):
    bn = (df.language == "bn") | (df.comment.map(lambda t: script_id(t, dominant=0.5)) == "bn")
    assert not bn.any(), f"{int(bn.sum())} Bengali rows in the {what}: Bengali is test-only (zero-shot)"


def training_pool(config):
    df = pd.concat([_family(f) for f in POOL_CONFIGS[config]], ignore_index=True)
    assert_no_bengali(df)
    assert set(df.stance) <= set(LABELS) and (df.group_id != "").all()
    return df


def test_sets():
    """Fixed test sets, never used for training or model selection. Bengali sets are zero-shot cross-lingual."""
    syn = pd.read_csv(SYNTHETIC, dtype=str, keep_default_na=False)
    syn = syn[syn.split == "test"]
    pilot = _read(PILOT, source="team-authored pilot (synthetic)")
    out = {"en_test": _read(ENG.format("test"), language="en", phenomenon="")}
    for lang in ("hi", "bn"):
        out[f"{lang}_translated"] = _read(TRANSLATED.format(lang, "test"), language=lang, phenomenon="")
        out[f"{lang}_synthetic"] = _std(syn[syn.language == lang], "synthetic test")
        out[f"{lang}_pilot"] = pilot[pilot.language == lang].reset_index(drop=True)
        if lang == "hi" and youtube_available():
            out["hi_youtube"] = load_youtube()[1][STD_COLS]  # the only REAL Hindi test set
    return out


def report_youtube():
    msg = (f"[data] YouTube labels FOUND ({YOUTUBE}): configuration D and the hi_youtube test set are used"
           if youtube_available() else f"[data] YouTube labels NOT found ({YOUTUBE}): running without them (best config C)")
    print(msg)
    return youtube_available()


if __name__ == "__main__":
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "t.csv")
    pd.DataFrame({"Comment": ["a", "b", "c", "d"], "Label": ["None", "Favor", "AGAINST", "neutral"]}).to_csv(p, index=False)
    # gotcha 1 regression: naive pandas loses the class, ours keeps it
    assert pd.read_csv(p)["Label"].isna().sum() == 1
    out = load(p, default_source="unit-test")
    assert out["stance"].tolist() == ["None", "Favour", "Against", "None"]  # naive read would have given NaN, not "None"
    assert (out["stance"] == "None").sum() == 2
    # unmapped label must raise, not drop
    pd.DataFrame({"text": ["a"], "label": ["maybe"]}).to_csv(p, index=False)
    try:
        load(p)
        raise AssertionError("unmapped label did not raise")
    except ValueError as e:
        assert "maybe" in str(e)
    # blank label raises by default, is dropped (and kept aside) only when asked
    pd.DataFrame({"text": ["a", "b"], "stance": ["Favour", ""], "agreement": ["0.875", ""], "id": ["1", "2"]}).to_csv(p, index=False)
    try:
        load(p)
        raise AssertionError("blank label did not raise")
    except ValueError:
        pass
    kept = load(p, on_blank="drop", default_source="t")
    assert len(kept) == 1 and len(kept.attrs["dropped_blank"]) == 1
    # agreement split
    pd.DataFrame({"text": ["a", "b"], "stance": ["Favour", "None"], "agreement": ["0.75", "gold"]}).to_csv(p, index=False)
    ag = load(p, default_source="t")
    assert ag["label_source"].tolist() == ["majority_vote_8", "published_gold"]
    assert ag["agreement"].iloc[0] == 0.75 and np.isnan(ag["agreement"].iloc[1])
    # validation gate
    ok = pd.DataFrame({"comment": ["x", "y"], "stance": ["Favour", "None"], "source": ["s", "s"]})
    validate(ok, "ok")
    for bad, why in [(ok.assign(stance=["Favour", "Maybe"]), "label"), (ok.assign(comment=["x", "x"]), "dup"),
                     (ok.assign(source=["s", ""]), "source"), (ok.assign(stance=["Favour", np.nan]), "nan")]:
        try:
            validate(bad, why)
            raise AssertionError(f"validate accepted bad file: {why}")
        except ValueError:
            pass
    # Round 2: prediction files keep the literal "None" label and probability column order
    toy = pd.DataFrame({"id": ["a", "b"], "stance": ["None", "Favour"], "language": ["hi", "bn"],
                        "phenomenon": ["plain", ""], "source": ["s", "s"]})
    pp = os.path.join(d, "preds", "p.csv")
    write_preds(toy, [[0.1, 0.2, 0.7], [0.8, 0.1, 0.1]], pp)
    back = pd.read_csv(pp, dtype=str, keep_default_na=False)
    assert back.pred.tolist() == ["None", "Favour"] and back.gold.tolist() == ["None", "Favour"]
    assert set(CONFIGS["C_full"]) >= set(CONFIGS["B_translated"]) >= set(CONFIGS["A_english"])
    # partial synthetic data must be invisible to training and evaluation; complete data loads
    import json
    SYNTHETIC, SYN_STATS = os.path.join(d, "syn.csv"), os.path.join(d, "syn_stats.json")  # module globals, test paths
    toy.assign(comment=["x", "y"], split="test").to_csv(SYNTHETIC, index=False)
    json.dump({"complete": False}, open(SYN_STATS, "w"))
    assert load_part("synthetic", "test") is None and synthetic_verified() == "no complete synthetic data"
    json.dump({"complete": True}, open(SYN_STATS, "w"))
    assert len(load_part("synthetic", "test")) == 2
    # final system: toy files under module globals (works on a fresh clone without the git-ignored data)
    ENG, TRANSLATED, PILOT, YOUTUBE = (os.path.join(d, n) for n in ("en_{}.csv", "{}_{}.csv", "pilot.csv", "yt.csv"))
    lab = LABELS * 4
    for s in ("train", "val", "test"):
        pd.DataFrame({"id": [f"{s}{i}" for i in range(12)], "comment": [f"english {s} {i}" for i in range(12)], "stance": lab,
                      "source": "GWSD"}).to_csv(ENG.format(s), index=False)
        for lang, word in (("hi", "हिंदी"), ("bn", "বাংলা")):
            pd.DataFrame({"id": [f"{lang}_{s}{i}" for i in range(12)], "source_id": [f"{s}{i}" for i in range(12)],
                          "comment": [f"{word} {s} {i}" for i in range(12)], "stance": lab, "language": lang, "split": s,
                          "source": "machine-translated"}).to_csv(TRANSLATED.format(lang, s), index=False)
    pd.DataFrame([{"id": f"syn{l}{s}{i}", "comment": f"{'हिंदी' if l == 'hi' else 'বাংলা'} {s}{i}", "stance": LABELS[i % 3],
                   "language": l, "phenomenon": "sarcasm" if i % 4 == 0 else "plain", "split": s, "source": "synthetic"}
                  for l in ("hi", "bn") for s in ("train", "val", "test") for i in range(6)]).to_csv(SYNTHETIC, index=False)
    pd.DataFrame({"id": ["P1", "P2"], "comment": ["हिंदी", "বাংলা"], "stance": ["None", "Favour"], "language": ["hi", "bn"],
                  "phenomenon": "plain"}).to_csv(PILOT, index=False)
    pc = training_pool("C")
    assert set(pc.family) == {"EN", "HI-TR", "HI-SYN"} and len(pc) == 24 + 24 + 12
    tr = pc[pc.family == "HI-TR"]
    assert set(tr.group_id) == set(pc[pc.family == "EN"].group_id)  # a sentence and its translation share a group
    assert set(pc[pc.family == "HI-SYN"].sarcasm) == {"0", "1"} and set(pc[pc.family != "HI-SYN"].sarcasm) == {""}
    assert best_config() == "C" and "hi_youtube" not in test_sets()
    try:
        training_pool("D")
        raise AssertionError("D without YouTube data did not fail")
    except AssertionError as e:
        assert "not found" in str(e)
    try:
        assert_no_bengali(pc.assign(comment="এটা বাংলা লেখা", language="hi").head(1))
        raise AssertionError("Bengali text passed the guard")
    except AssertionError as e:
        assert "Bengali rows" in str(e)
    pd.DataFrame({"id": [f"yt_{i}" for i in range(30)], "text": [f"garmi hai bhai {i}" for i in range(30)],
                  "stance": LABELS * 10, "sarcastic": ["yes", "no", "no"] * 10, "video_id": [f"v{i % 10}" for i in range(30)]
                  }).to_csv(YOUTUBE, index=False)
    ytr, yte = load_youtube()
    assert len(ytr) + len(yte) == 30 and not set(ytr.group_id) & set(yte.group_id)  # whole videos held out
    assert best_config() == "D" and "HI-YT" in set(training_pool("D").family)
    ts = test_sets()
    assert list(ts) == ["en_test", "hi_translated", "hi_synthetic", "hi_pilot", "hi_youtube", "bn_translated", "bn_synthetic",
                        "bn_pilot"] and set(ts["bn_synthetic"].language) == {"bn"}
    print("data.py self-check passed")
