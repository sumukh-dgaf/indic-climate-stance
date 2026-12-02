"""Gradio Space: stance toward "Climate change and global warming is a serious concern." for Hindi/Bengali comments.

Tab 1: one comment -> label, three probabilities, sarcasm probability, detected script.
Tab 2: upload input.csv (Id, text) -> download output_25.csv (Id, label), same contract as src/predict_file.py.
Tab 3: API usage. The model is loaded once at startup: models/final locally, else the Hugging Face model repo in
MODEL_REPO. INT8=1 loads dynamic int8 (only if outputs/final/cpu_benchmark.json said use_int8).
"""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for src in (os.path.join(HERE, "src"), os.path.join(HERE, "..", "..", "src")):  # Space build copy, or the repo
    if os.path.isdir(src):
        sys.path.insert(0, src)
        break

import gradio as gr  # noqa: E402
from data import LABELS  # noqa: E402
from predict_file import load_final, predict_file  # noqa: E402
from preprocess import script_id  # noqa: E402

MODEL_REPO = os.environ.get("MODEL_REPO", "")
LOCAL = os.path.join(HERE, "..", "..", "models", "final")


def model_dir():
    for d in (LOCAL, os.path.join(HERE, "..", "..", "models", "M5-xlmrL_D")):  # the Drive download is M5-xlmrL_D/
        if os.path.isdir(d):
            return d
    from huggingface_hub import snapshot_download
    return snapshot_download(MODEL_REPO)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


t0 = time.time()
DEVICE = device()
PREDICT = load_final(model_dir(), int8=os.environ.get("INT8") == "1" and DEVICE == "cpu", device=DEVICE)
print(f"model loaded on {DEVICE} in {time.time() - t0:.1f} s")
SHARE_URL = os.environ.get("SPACE_HOST", "")  # set by deploy/run_local.py after launch
SCRIPTS = {"hi": "Hindi (Devanagari)", "bn": "Bengali", "latin": "Latin (English or Romanised)", "mixed": "mixed",
           "other": "no letters"}


def classify(comment):
    probs, sarcasm = PREDICT([comment or ""])
    p = {lab: round(float(v), 4) for lab, v in zip(LABELS, probs[0])}
    return (LABELS[int(probs[0].argmax())], p, round(float(sarcasm[0]), 4) if sarcasm is not None else None,
            SCRIPTS[script_id(comment or "", dominant=0.5)])


def predict_csv(file, labels="Favour,Against,None"):
    names = [x.strip() for x in (labels or "Favour,Against,None").split(",")]
    if len(names) != 3 or not all(names):
        raise gr.Error("Label names: give exactly three, for Favour,Against,None in that order")
    out = os.path.join(tempfile.mkdtemp(), "output_25.csv")
    predict_file(file if isinstance(file, str) else file.name, out, PREDICT, labels=names)
    return out


API = """
**Python** (`pip install gradio_client`):
```python
from gradio_client import Client, handle_file
c = Client("SPACE_ID")
print(c.predict("ये सब मीडिया का ड्रामा है", api_name="/classify"))
c.predict(handle_file("input.csv"), "Favour,Against,None", api_name="/predict_csv")  # path of output_25.csv
```
**curl** (two steps: submit, then read the result):
```bash
curl -X POST https://SPACE_HOST/gradio_api/call/classify -H "Content-Type: application/json" \\
     -d '{"data": ["ये सब मीडिया का ड्रामा है"]}'          # -> {"event_id": "..."}
curl -N https://SPACE_HOST/gradio_api/call/classify/EVENT_ID
```
Input CSV: columns `Id` and `text` (UTF-8). Output: `Id,label` with every Id in the same order; label is Favour, Against or None.
"""

with gr.Blocks(title="Climate stance (Hindi/Bengali)") as demo:
    gr.Markdown("## Stance toward: *Climate change and global warming is a serious concern.*\n"
                "Trained on English + Hindi only; Bengali is zero-shot cross-lingual transfer. Research prototype.")
    with gr.Tab("Single comment"):
        txt = gr.Textbox(label="Comment (Hindi, Bengali, English, Romanised)", lines=3)
        btn = gr.Button("Classify")
        outs = [gr.Textbox(label="Stance"), gr.Label(label="Probabilities"), gr.Number(label="Sarcasm probability"),
                gr.Textbox(label="Detected script")]
        btn.click(classify, txt, outs, api_name="classify")
    with gr.Tab("CSV file"):
        inp = gr.File(label="input.csv (Id, text)", file_types=[".csv"])
        names = gr.Textbox(value="Favour,Against,None", label="Label names written for Favour,Against,None (in that order)")
        out = gr.File(label="output_25.csv")
        gr.Button("Predict all rows").click(predict_csv, [inp, names], out, api_name="predict_csv")
    with gr.Tab("API"):
        api_md = gr.Markdown()
    # filled on every page load, so it shows the public URL that exists only after launch
    demo.load(lambda: API.replace("SPACE_ID", SHARE_URL or os.environ.get("SPACE_ID", "<public URL>"))
              .replace("https://SPACE_HOST", SHARE_URL.rstrip("/") or "https://<host>"), None, api_md)

if __name__ == "__main__":
    demo.queue().launch()
