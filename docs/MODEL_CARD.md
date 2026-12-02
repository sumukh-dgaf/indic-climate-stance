# Model card: M5-xlmrL_D

**What it is.** A sarcasm-aware stance network (SASN) on `xlm-roberta-large` that labels a comment's stance toward
*"Climate change and global warming is a serious concern."* as **Favour**, **Against** or **None**. Trained on English +
Hindi only; **Bengali is zero-shot cross-lingual transfer**. Full configuration: [`configs/final_model.json`](../configs/final_model.json).

**Intended use.** Research and teaching (CSET346 NLP, Bennett University, group 25): classifying Hindi and Bengali
social-media comments about climate change. Not for decisions about people, moderation or any commercial use.

**Training data.** Pool D (5,660 rows: EN 2,059, HI-TR 2,059, HI-SYN 1,156, HI-YT 386):
English GWStance + SemEval-2016 (human-labelled), NLLB-200 Hindi translations, Gemini-generated Hindi comments
(LLM-generated), and Hindi YouTube comments labelled by one annotator. No Bengali text.

**Training.** Google Colab T4, 14.6 min; lr 1e-05, micro-batch
8 x 4 accumulation, up to 5 epochs,
seed 42; early stopping on a 599-row group validation split;
chosen epoch 4 (validation macro-F1 0.768).

**Metrics.** 5-fold group CV on pool C (model choice): macro-F1 0.783 +/- 0.023.
Fixed test sets, evaluated once (95% bootstrap CI):

| Test set | n | macro-F1 [95% CI] | accuracy |
|---|---|---|---|
| en_test | 349 | 0.734 [0.67-0.80] | 0.782 |
| hi_translated | 349 | 0.726 [0.66-0.79] | 0.791 |
| hi_synthetic | 300 | 0.871 [0.83-0.91] | 0.870 |
| hi_pilot | 75 | 0.877 [0.79-0.95] | 0.880 |
| hi_youtube | 114 | 0.530 [0.41-0.66] | 0.737 |
| bn_translated (zero-shot) | 349 | 0.641 [0.58-0.70] | 0.731 |
| bn_synthetic (zero-shot) | 300 | 0.787 [0.74-0.83] | 0.787 |
| bn_pilot (zero-shot) | 75 | 0.823 [0.72-0.90] | 0.827 |

**Limitations.** No test set is an independent, multi-annotator sample of real comments; hi_youtube (real comments) is small,
from one annotator, and scores far lower than the proxy sets. Sarcasm and the rare Against class are the main errors.
Single training seed.

**Licence.** Research and non-commercial use only: the training data includes NLLB-200 output (CC-BY-NC-4.0) and
GWStance text (no licence file).

**Get the model.** https://drive.google.com/drive/folders/1OO5c3fUtgazUIDcv93FlabehMjsvXi_7?usp=sharing (Google Drive, view-only; the model is in the subfolder final_D/models/M5-xlmrL_D/). Download the folder `M5-xlmrL_D` and put it at `models/M5-xlmrL_D/` (files:
`model.pt`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `run_info.json`).

**Run it.**
```bash
python src/predict_file.py --input input.csv --out output_25.csv --model-dir models/M5-xlmrL_D
python deploy/run_local.py      # web app + API with a public link (uses models/final/, else models/M5-xlmrL_D/)
```
