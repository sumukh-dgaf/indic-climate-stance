# Detecting Stance in Media on Global Warming for Indic Languages

CSET346 Natural Language Processing, Bennett University, group 25. Instructor: Dr. Supriya Chanda.

Classify a Hindi or Bengali comment by its stance toward the claim

> **"Climate change and global warming is a serious concern."**

as **Favour**, **Against** or **None** (metric: macro-F1).

**Objective (instructor):** train on the high-resource language and generalise to the low-resource ones. We train on
**English + Hindi only**; **Bengali is never used for training, validation, oversampling or model selection**, so every
Bengali result is **zero-shot cross-lingual transfer**.

* **Live demo / API:** hosted from the team laptop with a public Gradio link (see [Deployment](#deployment)); the
  trained weights are on the Hugging Face Hub (model repo: link added once created).
* **Paper:** [`docs/Technical_Paper.docx`](docs/Technical_Paper.docx) (PDF alongside). **Architecture:** [`docs/architecture.png`](docs/architecture.png).
* **All results:** [`outputs/final/results.md`](outputs/final/results.md) (generated; every number comes from saved outputs).

![architecture](docs/architecture.png)

## Results

<!-- FINAL:START -->
5-fold group cross-validation on training pool C (English + Hindi only), macro-F1 mean +/- std:

| Model | macro-F1 | accuracy |
|---|---|---|
| M1: TF-IDF + LogReg (class weights) | 0.671 +/- 0.015 | 0.678 |
| M2: TF-IDF + SMOTE + LogReg | 0.671 +/- 0.013 | 0.679 |
| M3: Frozen IndicBERT v2 + SMOTE + LogReg | 0.644 +/- 0.009 | 0.660 |
| M4: Fine-tuned IndicBERT v2 (Round 2 head) | 0.757 +/- 0.018 | 0.763 |
| M5: SASN: sarcasm-aware stance network (proposed) | 0.747 +/- 0.018 | 0.751 |
| M5-muril: SASN, encoder google/muril-base-cased | 0.716 +/- 0.021 | 0.726 |
| M5-xlmrL: SASN, encoder xlm-roberta-large | 0.783 +/- 0.023 | 0.784 |

Chosen: **M5-xlmrL** (highest mean CV macro-F1 (M5-xlmrL)). Final model **M5-xlmrL_D**, evaluated once on every fixed test set (macro-F1 [95% bootstrap CI]; bn_* = zero-shot Bengali):

| Test set | n | macro-F1 [95% CI] | accuracy |
|---|---|---|---|
| en_test | 349 | 0.734 [0.67-0.80] | 0.782 |
| hi_translated | 349 | 0.726 [0.66-0.79] | 0.791 |
| hi_synthetic | 300 | 0.871 [0.83-0.91] | 0.870 |
| hi_pilot | 75 | 0.877 [0.79-0.95] | 0.880 |
| hi_youtube | 114 | 0.530 [0.41-0.66] | 0.737 |
| bn_translated | 349 | 0.641 [0.58-0.70] | 0.731 |
| bn_synthetic | 300 | 0.787 [0.74-0.83] | 0.787 |
| bn_pilot | 75 | 0.823 [0.72-0.90] | 0.827 |
<!-- FINAL:END -->

No test set is official. Hindi/Bengali tests are machine-translated English (NLLB-200), LLM-generated comments
(human-reviewed), the team pilot, and **hi_youtube**, held-out videos of real YouTube comments labelled by one annotator
(small; few Against rows, so its interval is wide). Single training seed.

## Data

| Data | Provenance | Use | In git? |
|---|---|---|---|
| GWStance + SemEval-2016 (English) | human-labelled (8-annotator majority; published gold) | training, English test | no: GWStance has no licence; rebuilt by `src/build_english_merged.py` |
| NLLB-200 translations (Hindi, Bengali) | machine-translated after splitting | Hindi: training; Bengali: test only | no (derived from GWStance) |
| Gemini synthetic comments (Hindi, Bengali) | LLM-generated, filtered by a judge model; 600 test rows human-reviewed | Hindi: training; both: test | yes, `data/synthetic/` |
| YouTube comments (Hindi) | YouTube Data API, 40 videos; 500 labelled by one annotator (25 hidden repeats for self-consistency) | training + held-out-video test | labels yes (`data/youtube/youtube_hindi_stance.csv`); raw download no |
| Team pilot (Hindi, Bengali) | team-authored, 150 comments | test only | yes |

Statistics: `outputs/final/results.md`, `outputs/youtube_dataset_stats.md`, `data/youtube/collection_stats.md`,
`data/synthetic/generation_stats.json`. Labelling guides: `docs/LABELLING_GUIDE.md`, `docs/LABELLING_GUIDE_YOUTUBE.md`.

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU (RTX 50-series needs CUDA 12.8)
pip install -r requirements.txt                          # pinned, incl. demoji and imbalanced-learn
```

## Reproduce

```bash
python src/build_english_merged.py        # English GWStance + SemEval (needs internet)
python src/make_splits.py                 # English train/val/test splits
python src/translate.py                   # NLLB-200 Hindi/Bengali translations (GPU)
python src/generate_synthetic.py --no-api # rebuild the synthetic set from the committed raw Gemini responses
python src/scrape_youtube.py              # YouTube Data API download + Hindi filter (asks for the API key, hidden)
python src/merge_labels.py                # labelled workbook -> data/youtube/youtube_hindi_stance.csv
python -u src/experiments.py cv           # 5-fold group CV of M1-M5 on the training pool
python -u src/experiments.py cv3b M5-muril M5-xlmrL   # encoder variants with the SASN head
python -u src/experiments.py full         # transfer study (SASN on configurations A-D) + M4
python src/experiments.py report          # model choice by CV, final retrain, test results, figures, README table
```

Predict a file (the evaluation format: `Id,text` in, `Id,label` out, every row, same order):

```bash
python src/predict_file.py --input input.csv --out output_25.csv
```

Every script has an assert-based self-check that needs no network or GPU: `python src/<script>.py --check`
(older scripts: `python src/<script>.py`).

## Deployment

```bash
python deploy/run_local.py      # loads models/final/ (GPU if present, else CPU), starts the web app with a public link
```

It prints the local URL and a public `https://....gradio.live` URL and writes both to `deploy/last_url.txt`. **The public
link is live only while the laptop keeps the app running**; restarting gives a new link. The app has three tabs:
a single comment (label, three probabilities, sarcasm probability, detected script); a CSV upload (`input.csv` with
`Id,text` -> download `output_25.csv` with `Id,label`, every row, same order); and API usage with a `gradio_client`
example for the current public URL. `python deploy/test_share.py` checks a running link end to end.

* **Weights:** public Hugging Face model repo (link added once created): `python deploy/upload_model.py --repo <user>/<name>`
  after `huggingface-cli login`. Licence CC-BY-NC-4.0 (research use; see the model card).
* **Hugging Face Space:** `deploy/space/` is ready to deploy as a Space (`python deploy/build_space.py` copies the code
  it needs), but Gradio Spaces now need a paid tier, so it is not hosted there.
* **Offline fallback** (no web server needed): `python src/predict_file.py --input input.csv --out output_25.csv`.
* CPU cost of the final model (`outputs/final/cpu_benchmark.json`): see the paper's Deployment section; dynamic int8 was
  rejected because it cost far more than 0.005 macro-F1.

## Method in one paragraph

Preprocessing (`src/preprocess.py`, shared by training and inference): NFC, URLs/@mentions/HTML entities removed,
repeated characters collapsed, emoji replaced by their text (demoji) plus five emoji features. Input: (English claim,
comment). Models: M1 TF-IDF + logistic regression; M2 TF-IDF + SMOTE; M3 frozen IndicBERT v2 + SMOTE (SMOTE interpolates
feature vectors and cannot create text, so it is used only with these two); M4 fine-tuned IndicBERT v2; M5 SASN, the
sarcasm-aware stance network (`src/sasn.py`): a multilingual encoder, [CLS] + mean pooling, a sarcasm branch trained
with a masked auxiliary loss, an emoji projection, and a fused stance head. Model choice by 5-fold StratifiedGroupKFold
cross-validation (a sentence and its translation share a fold; YouTube comments group by video); test sets are never
used for the choice.

## Repository

```
src/        data.py (training pools, test sets)  preprocess.py  sasn.py (M4, M5)  experiments.py (CV, transfer, report)
            predict_file.py (input.csv -> output_25.csv)  scrape_youtube.py  make_labelling_sample.py  merge_labels.py
            generate_synthetic.py  translate.py  make_paper.py  make_architecture.py  make_deck.py  (+ Round 2 scripts)
deploy/     space/ (Gradio app, requirements, card)  build_space.py
data/       synthetic/  youtube/  review/  pilot_indic_stance.csv  (English and translated text are git-ignored)
outputs/    final/ (CV folds, predictions, results, figures)  youtube_dataset_stats.*  (+ Round 2 and Milestone 1)
docs/       Technical_Paper.docx/.pdf  architecture.png/.svg  CONTRIBUTIONS.md  HANDOFF.md  labelling guides
```

Earlier milestones (TF-IDF baseline, Round 2 transformer study and report) are preserved at git tag `round2-final`.

## Team

| Name | Enrolment |
|---|---|
| Sumukh Gupta (repository owner) | S24CSEU0570 |
| Neya Tripathi | S24CSEU0609 |
| Aaditya Goel | S24CSEU0614 |
| Kushika Mishra | S24CSEU0652 |
| Eklavya Sharma | S24CSEU0798 |

Responsibilities: [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md). Claude (Anthropic) was used as a coding assistant.
