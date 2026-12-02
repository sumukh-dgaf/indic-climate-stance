# Detecting Stance in Media on Global Warming for Indic Languages

CSET346 Natural Language Processing, Bennett University, group 25. Instructor: Dr. Supriya Chanda.

Classify a Hindi or Bengali comment by its stance toward the claim

> **"Climate change and global warming is a serious concern."**

as **Favour**, **Against** or **None** (metric: macro-F1).

**Objective (instructor):** train on the high-resource language and generalise to the low-resource ones. We train on
**English + Hindi only** and test on **Hindi and Bengali**. **Bengali is never used for training, validation, SMOTE or
model selection**, so every Bengali result is **zero-shot cross-lingual transfer** (enforced in code by
`data.assert_no_bengali`).

**Final model:** `M5-xlmrL_D`, a sarcasm-aware stance network (SASN) on XLM-RoBERTa large, trained on pool D (English +
Hindi). Configuration: [`configs/final_model.json`](configs/final_model.json). Model card: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

| Document | File |
|---|---|
| Technical paper (5 pages) | [`docs/Technical_Paper.pdf`](docs/Technical_Paper.pdf) |
| Final progress report (2 pages) | [`docs/Final_Progress_Report.pdf`](docs/Final_Progress_Report.pdf) |
| Final presentation (10 slides) | [`outputs/Final_Deck.pptx`](outputs/Final_Deck.pptx) |
| Block diagram | [`docs/architecture.png`](docs/architecture.png) |
| All results (generated) | [`outputs/final/results.md`](outputs/final/results.md) |
| Evaluation-day runbook | [`docs/EVALUATION_DAY.md`](docs/EVALUATION_DAY.md) |

## Live demo (web app + API)

The app runs on the team laptop and is published through a free **Cloudflare quick tunnel**:

```bash
winget install --id Cloudflare.cloudflared -e      # once
python deploy/run_local.py                         # loads the model, starts the app, opens the tunnel
```

The public `https://<random words>.trycloudflare.com` link is printed in the terminal (`PUBLIC URL: ...`) and written to
`deploy/last_url.txt`. **The link is live only while the laptop keeps `run_local.py` running**; each start gives a new
link. The app has three tabs: a single comment (label, three probabilities, sarcasm probability, detected script); a
CSV upload (`input.csv` -> `output_25.csv`); and API usage for the current link.

`python deploy/test_share.py` tests a running link end to end (20 comments, then a 1,000-row file) and writes
`deploy/share_test.json`. Last run through the public link: 20 comments in 7.9 s, 1,000 rows in 6.5 s, every Id
returned in order.

## Get the model

Weights (2.2 GB, not in git): [Google Drive folder (view-only)](https://drive.google.com/drive/folders/1OO5c3fUtgazUIDcv93FlabehMjsvXi_7?usp=sharing); the model is in the subfolder `final_D/models/M5-xlmrL_D/`.
Download the folder `M5-xlmrL_D` and put it at **`models/M5-xlmrL_D/`** (`model.pt`, `config.json`, `tokenizer.json`,
`tokenizer_config.json`, `run_info.json`). The scripts look in `models/final/` first, then `models/M5-xlmrL_D/`.

## Setup

```bash
git clone https://github.com/sumukh-dgaf/indic-climate-stance.git && cd indic-climate-stance
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128   # GPU; CPU works without this line
pip install -r requirements.txt                          # all versions pinned
```

## Generate predictions

Input: `input.csv` with columns `Id,text` (UTF-8; `ID`/`id`/`Text` also accepted). Output: `output_25.csv` with columns
`Id,label`, one row per input row, **same Ids, same order**, label `Favour`, `Against` or `None`.

**Command line** (no web server needed):

```bash
python src/predict_file.py --input input.csv --out output_25.csv --model-dir models/M5-xlmrL_D
python src/predict_file.py --input input.csv --out output_25.csv --labels FAVOR,AGAINST,NONE   # other label names
```

1,000 rows took 27.1 s on the laptop GPU ([`deploy/cli_test.txt`](deploy/cli_test.txt)).

**Web app:** open the public link -> tab *CSV file* -> upload `input.csv` -> *Predict all rows* -> download `output_25.csv`.

**API** (`pip install gradio_client`; use the current public link):

```python
from gradio_client import Client, handle_file
c = Client("https://<link>.trycloudflare.com")
print(c.predict("ये सब मीडिया का ड्रामा है", api_name="/classify"))          # label, probabilities, sarcasm, script
out = c.predict(handle_file("input.csv"), "Favour,Against,None", api_name="/predict_csv")   # path of output_25.csv
```

The second argument of `/predict_csv` is the three label names to write, for Favour, Against and None in that order.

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

![architecture](docs/architecture.png)

## Data

| Data | Source | Use | In git? |
|---|---|---|---|
| GWStance (English) | [github.com/yiweiluo/GWStance](https://github.com/yiweiluo/GWStance), 8-annotator majority | training, English test | no (no licence); rebuilt by `src/build_english_merged.py` |
| SemEval-2016 Task 6, climate target (English) | [TweetEval on Hugging Face](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (`stance_climate`), published gold | training, English test | no; rebuilt by the same script |
| Hindi and Bengali translations | [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M), translated after splitting | Hindi: training; Bengali: test only | no (derived from GWStance) |
| Synthetic comments (Hindi, Bengali) | [Gemini API](https://ai.google.dev/gemini-api/docs) (generator and a different judge model); 600 test rows human-reviewed | Hindi: training; both: test | yes, `data/synthetic/` |
| YouTube comments (Hindi) | [YouTube Data API v3](https://developers.google.com/youtube/v3), 40 videos ([`data/youtube/video_ids.txt`](data/youtube/video_ids.txt)); 500 labelled by one annotator | training + held-out-video test | labels yes ([`data/youtube/youtube_hindi_stance.csv`](data/youtube/youtube_hindi_stance.csv)); raw download no |
| Team pilot (Hindi, Bengali) | written by the team, 150 comments | test only | yes |

Statistics: [`outputs/final/results.md`](outputs/final/results.md), [`outputs/youtube_dataset_stats.md`](outputs/youtube_dataset_stats.md),
[`data/youtube/collection_stats.md`](data/youtube/collection_stats.md), `data/synthetic/generation_stats.json`. Annotation
guidelines: [`docs/LABELLING_GUIDE.md`](docs/LABELLING_GUIDE.md), [`docs/LABELLING_GUIDE_YOUTUBE.md`](docs/LABELLING_GUIDE_YOUTUBE.md).

## Reproduce training

```bash
python src/build_english_merged.py        # English GWStance + SemEval (needs internet)
python src/make_splits.py                 # English train/val/test splits
python src/translate.py                   # NLLB-200 Hindi/Bengali translations (GPU)
python src/generate_synthetic.py --no-api # rebuild the synthetic set from the committed raw Gemini responses
python src/scrape_youtube.py              # YouTube Data API download + Hindi filter (asks for the API key, hidden)
python src/merge_labels.py                # labelled workbook -> data/youtube/youtube_hindi_stance.csv
python -u src/experiments.py cv           # 5-fold group CV of M1-M5 on training pool C
python -u src/experiments.py cv3b M5-muril M5-xlmrL   # encoder variants with the SASN head
python src/experiments.py report          # model choice by CV, test results, figures, this README's results table
```

The final model was trained on a free Colab T4: [`notebooks/train_final_colab.ipynb`](notebooks/train_final_colab.ipynb)
(bundle built by `python src/make_colab_bundle.py`; it runs `python src/experiments.py full M5-xlmrL D`). Model docs:
`python src/make_model_docs.py`; paper: `python src/make_paper.py`; deck: `python src/make_deck.py`; report:
`python src/make_report.py`; block diagram: `python src/make_architecture.py`.

Every script has an assert-based self-check that needs no network, GPU or model files: `python <script>.py --check`
(older Round 2 scripts: `python src/<script>.py`).

## Method in one paragraph

Preprocessing (`src/preprocess.py`, shared by training and inference): NFC, URLs/@mentions/HTML entities removed,
repeated characters collapsed, emoji replaced by their text (demoji) plus five emoji features. Input: (English claim,
comment). Models: M1 TF-IDF + logistic regression; M2 TF-IDF + SMOTE; M3 frozen IndicBERT v2 + SMOTE (SMOTE interpolates
feature vectors and cannot create text, so it is used only with these two); M4 fine-tuned IndicBERT v2; M5 SASN
(`src/sasn.py`): a multilingual encoder, [CLS] + mean pooling, a sarcasm branch trained with a masked auxiliary loss, an
emoji projection, and a fused stance head. Model choice by 5-fold StratifiedGroupKFold cross-validation (a sentence and
its translation share a fold; YouTube comments group by video); test sets are never used for the choice.

## Repository

```
src/        data.py (training pools, test sets)  preprocess.py  sasn.py (M4, M5)  experiments.py (CV, final run, report)
            predict_file.py (input.csv -> output_25.csv)  scrape_youtube.py  merge_labels.py  generate_synthetic.py
            translate.py  make_paper.py  make_report.py  make_deck.py  make_architecture.py  make_model_docs.py
deploy/     run_local.py (app + Cloudflare tunnel)  test_share.py (end-to-end test)  space/app.py (Gradio app)
configs/    final_model.json (final model configuration, generated)
notebooks/  train_final_colab.ipynb (final training on Colab)
data/       synthetic/  youtube/  review/  pilot_indic_stance.csv  (English and translated text are git-ignored)
outputs/    final/ (CV folds, predictions, results, figures)  Final_Deck.pptx  (+ Round 2 and Milestone 1)
docs/       Technical_Paper  Final_Progress_Report  MODEL_CARD.md  architecture.png  EVALUATION_DAY.md  VIVA_PREP.md
            CONTRIBUTIONS.md  labelling guides
```

Earlier milestones (TF-IDF baseline, Round 2 transformer study and report) are preserved at git tag `round2-final`.

## Team

| Name | Enrolment | Role |
|---|---|---|
| Sumukh Gupta | S24CSEU0570 | Models, training and deployment: data splits and configurations, YouTube data collection (scraping) and labelling of 500 comments, SASN model with XLM-R large, 5-fold cross-validation with SMOTE baselines, Colab training, deployment and the prediction pipeline |
| Neya Tripathi | S24CSEU0609 | Dataset generation and translation: the synthetic Gemini dataset, the machine-translated data, the Hindi human review of the synthetic test set, dataset statistics |
| Aaditya Goel | S24CSEU0614 | Evaluation and error analysis: metrics, confidence intervals, the three comparisons, the misclassified-example study |
| Kushika Mishra | S24CSEU0652 | Live demo testing: running the demo on 20 new comments and logging the results |
| Eklavya Sharma | S24CSEU0798 | Bengali review and Hindi-vs-Bengali analysis: the blind review of the 300 Bengali synthetic test rows and the comparison of model performance on Hindi vs Bengali |

Details: [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md). Claude (Anthropic) was used as a coding assistant.
