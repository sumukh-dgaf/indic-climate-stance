"""Predict stance for every row of an input CSV: input.csv (Id, text) -> output_25.csv (Id, label), same Ids, same order.

  python src/predict_file.py --input input.csv --out output_25.csv          the final model in models/final/
  python src/predict_file.py --input input.csv --out output_25.csv --labels Favour,Against,None
  python src/predict_file.py --benchmark       CPU time on 1,000 rows (fp32 and dynamic int8), model size, and whether int8
                                               keeps macro-F1 within 0.005 on the Hindi and Bengali tests -> outputs/final/
  python src/predict_file.py --check           I/O contract self-check with a stub model (no model files, network or GPU)
The id column may be called Id, ID or id; the text column text or Text. Empty text still gets a label. Output is UTF-8.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import LABELS  # noqa: E402
from preprocess import script_id  # noqa: E402

MODEL_DIR, GROUP_ID = "models/final", 25
SCRIPT_NAMES = {"hi": "Hindi", "bn": "Bengali"}


def load_final(model_dir=MODEL_DIR, int8=False, device="cpu"):
    """Rebuild the saved model offline (config + weights in model_dir). Returns texts -> (stance probs, sarcasm probs)."""
    import torch
    from transformers import AutoConfig, AutoTokenizer
    import sasn
    info = json.load(open(os.path.join(model_dir, "run_info.json")))
    assert info["labels"] == LABELS
    model = sasn.build(info["kind"], config=AutoConfig.from_pretrained(model_dir))
    model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu", weights_only=True))
    model.eval()
    if int8:  # dynamic int8: Linear layers quantised at load time, CPU only
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    model.to(device)
    tok = AutoTokenizer.from_pretrained(model_dir)
    max_len = info.get("settings", {}).get("max_len", 128)

    def predict(texts):
        enc = sasn.encode(tok, pd.DataFrame({"comment": list(texts)}), max_len)
        with torch.inference_mode():
            return sasn.predict(model, enc, device)
    predict.info, predict.model = info, model
    return predict


def read_input(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")  # "None" text stays text
    cols = {c.strip().lower(): c for c in df.columns}
    assert "id" in cols and "text" in cols, f"{path}: need columns Id and text, found {list(df.columns)}"
    return df[cols["id"]].tolist(), df[cols["text"]].tolist()


def predict_file(inp, out, predict, labels=LABELS):
    ids, texts = read_input(inp)
    probs = predict(texts)[0] if len(texts) else np.zeros((0, 3))
    pred = [labels[i] for i in np.asarray(probs).argmax(1)]
    res = pd.DataFrame({"Id": ids, "label": pred})
    assert len(res) == len(ids) and res.Id.tolist() == ids, "row count or order changed"
    res.to_csv(out, index=False, encoding="utf-8")
    back = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert back.columns.tolist() == ["Id", "label"] and back.Id.tolist() == ids and set(back.label) <= set(labels)
    scripts = pd.Series([SCRIPT_NAMES.get(script_id(t, dominant=0.5), "other") for t in texts]).value_counts().to_dict()
    print(f"rows {len(res)}; labels {res.label.value_counts().reindex(labels, fill_value=0).to_dict()}; scripts {scripts}; "
          f"wrote {out}")
    return res


def benchmark(model_dir=MODEL_DIR, n=1000):
    """CPU timing (fp32, int8) and the int8 accuracy check on all Hindi and all Bengali test rows."""
    import torch
    from evaluate import macro
    from data import test_sets
    torch.set_num_threads(os.cpu_count())
    ts = test_sets()
    hi = pd.concat([v for k, v in ts.items() if k.startswith("hi_")])
    bn = pd.concat([v for k, v in ts.items() if k.startswith("bn_")])
    sample = pd.concat([hi, bn]).comment.tolist()[:n]
    res = {"model_dir": model_dir, "rows_timed": len(sample), "cpu_threads": torch.get_num_threads(),
           "model_pt_mb": round(os.path.getsize(os.path.join(model_dir, "model.pt")) / 1e6, 1)}
    for name, q in (("fp32", False), ("int8", True)):
        t0 = time.time()
        predict = load_final(model_dir, int8=q)
        res[f"{name}_load_s"] = round(time.time() - t0, 1)
        for threads in (os.cpu_count(), 2):  # 2 threads ~ a free Hugging Face Space (2 vCPU)
            torch.set_num_threads(threads)
            t0 = time.time()
            predict(sample)
            res[f"{name}_seconds_{n}_rows_{threads}_threads"] = round(time.time() - t0, 1)
        torch.set_num_threads(os.cpu_count())
        res[f"{name}_macro_f1"] = {lang: round(macro(d.stance, [LABELS[i] for i in predict(d.comment)[0].argmax(1)]), 4)
                                   for lang, d in (("hindi_tests", hi), ("bengali_tests", bn))}
        if q:
            import io
            buf = io.BytesIO()
            torch.save(predict.model.state_dict(), buf)
            res["int8_state_dict_mb"] = round(buf.tell() / 1e6, 1)
        print(name, {k: v for k, v in res.items() if k.startswith(name)}, flush=True)
    drop = {lang: round(res["fp32_macro_f1"][lang] - res["int8_macro_f1"][lang], 4) for lang in res["fp32_macro_f1"]}
    res["int8_drop"] = drop
    res["use_int8"] = all(d <= 0.005 for d in drop.values())
    res["rule"] = "keep int8 only if macro-F1 drops <= 0.005 on both the Hindi and the Bengali tests"
    os.makedirs("outputs/final", exist_ok=True)
    json.dump(res, open("outputs/final/cpu_benchmark.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    return res


def selfcheck():
    import tempfile
    d = tempfile.mkdtemp()
    rng = np.random.default_rng(0)
    hi = ["ये गर्मी हर साल बढ़ रही है", "सब मीडिया का ड्रामा है", "वीडियो अच्छा है"]
    bn = ["এই গরম আর সহ্য হয় না", "সব মিডিয়ার নাটক", "ভিডিও ভালো"]
    texts = [hi[i % 3] for i in range(500)] + [bn[i % 3] for i in range(500)]
    for i, odd in zip(range(0, 1000, 97), ["", "😂😂", "Climate change is real", "None", "   ", "🙏", "nan", "", "x", "", "!!"]):
        texts[i] = odd
    ids = [f"T{n:04d}" for n in rng.permutation(1000)]  # Ids out of order on purpose: output must keep input order
    stub = lambda ts: (rng.dirichlet([1, 1, 1], len(ts)), None)  # noqa: E731
    for idcol in ("Id", "ID", "id"):
        p = os.path.join(d, f"in_{idcol}.csv")
        pd.DataFrame({idcol: ids, "text": texts}).to_csv(p, index=False)
        out = predict_file(p, os.path.join(d, "output_25.csv"), stub)
        back = pd.read_csv(os.path.join(d, "output_25.csv"), dtype=str, keep_default_na=False)
        assert len(back) == 1000 and back.Id.tolist() == ids and back.columns.tolist() == ["Id", "label"]
        assert set(back.label) <= set(LABELS) and (back.label != "").all()
    custom = predict_file(p, os.path.join(d, "o.csv"), stub, labels=["FAVOR", "AGAINST", "NONE"])
    assert set(custom.label) <= {"FAVOR", "AGAINST", "NONE"}
    # hostile Ids and text: leading zeros, number-like and NA-like Ids, duplicates (kept, in order), a UTF-8 BOM,
    # a "Text" header, quoted text with commas, quotes and newlines, mixed scripts
    odd_ids = ["001", "1e5", "0001", "NA", "None", "1.0", "001", "  7", "-3", "1e5"] * 100  # duplicates on purpose
    odd_txt = ['he said, "garmi bahut hai"', "line one\nline two, with comma", "ये climate change है 😂", "এটা বাংলা, ok?",
               "", "😡😡", "Global warming is a hoax", "मिश्रित বাংলা mix", "  ", "None"] * 100
    p = os.path.join(d, "odd.csv")
    pd.DataFrame({"ID": odd_ids, "Text": odd_txt}).to_csv(p, index=False, encoding="utf-8-sig")  # with BOM
    assert open(p, "rb").read(3) == b"\xef\xbb\xbf"
    ids_in, texts_in = read_input(p)
    assert ids_in == odd_ids and texts_in == odd_txt  # nothing converted, nothing dropped
    out = os.path.join(d, "output_25.csv")
    predict_file(p, out, stub)
    raw = open(out, encoding="utf-8").read()
    assert raw.startswith("Id,label\n") and not raw.startswith("﻿")  # exact header, no BOM written
    back = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert back.Id.tolist() == odd_ids and len(back) == 1000  # duplicates kept, order unchanged
    custom = predict_file(p, out, stub, labels=["FAVOR", "AGAINST", "NONE"])
    assert set(custom.label) <= {"FAVOR", "AGAINST", "NONE"}
    pd.DataFrame({"Id": [], "text": []}).to_csv(os.path.join(d, "empty.csv"), index=False)
    assert len(predict_file(os.path.join(d, "empty.csv"), os.path.join(d, "e.csv"), stub)) == 0
    try:
        pd.DataFrame({"Id": ["a"], "comment": ["x"]}).to_csv(os.path.join(d, "bad.csv"), index=False)
        read_input(os.path.join(d, "bad.csv"))
        raise AssertionError("missing text column accepted")
    except AssertionError as e:
        assert "need columns" in str(e)
    print("predict_file.py self-check passed (stub model, no network or GPU)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--out", default=f"output_{GROUP_ID}.csv")
    ap.add_argument("--labels", default=",".join(LABELS), help="output names for Favour,Against,None (in that order)")
    ap.add_argument("--model-dir", default=MODEL_DIR)
    ap.add_argument("--int8", action="store_true", help="dynamic int8 (use only if --benchmark says use_int8 true)")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return selfcheck()
    if a.benchmark:
        return benchmark(a.model_dir)
    labels = a.labels.split(",")
    assert len(labels) == 3, "--labels needs three names: Favour,Against,None"
    import torch
    device = "cpu" if a.int8 or not torch.cuda.is_available() else "cuda"  # int8 is CPU-only
    t0 = time.time()
    predict_file(a.input, a.out, load_final(a.model_dir, int8=a.int8, device=device), labels)
    print(f"{time.time() - t0:.1f} s on {device}")


if __name__ == "__main__":
    main()
