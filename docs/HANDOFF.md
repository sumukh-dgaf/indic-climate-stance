# Handoff: final system, end of 2026-12-01

All numbers below are read from files under `outputs/final/` (5-fold CV: `outputs/final/cv/*_fold*.json`;
tests: `outputs/final/results.json`). Nothing is running. Round 2 is preserved as git tag `round2-final`.

## Done

**Phase 0** tag `round2-final` (commit 3823a1e), pushed.
**Phase 1** `src/data.py`: training pools of English + Hindi only (EN, HI-TR, HI-SYN, HI-YT when the YouTube labels
exist) with `family`, `language`, `group_id`; configurations A-D; fixed test sets (English; Hindi translated /
synthetic / pilot / YouTube held-out videos when available; Bengali translated / synthetic / pilot = zero-shot); an
assert keeps Bengali-script rows out of every training pool. Pool C = 5,274 rows (EN 2,059, HI-TR 2,059, HI-SYN 1,156).
**Phase 2** `src/preprocess.py`: `preprocess()` (NFC, HTML entities, demoji, URLs, @mentions, repeats, whitespace) and
fixed-list emoji features, used for training and inference.
**Phase 3** `src/sasn.py` (M4, M5 = SASN, frozen embeddings), `src/experiments.py` (CV, transfer, ablation, report).

5-fold StratifiedGroupKFold (seed 42), training pool C, fold sizes 1,055 / 1,055 / 1,056 / 1,056 / 1,052:

| Model | macro-F1 mean +/- std | accuracy | EN rows | HI rows | GPU minutes (5 folds) |
|---|---|---|---|---|---|
| M1 TF-IDF + LogReg (class weights) | 0.671 +/- 0.015 | 0.678 | 0.599 | 0.706 | 0.5 |
| M2 TF-IDF + SMOTE + LogReg | 0.671 +/- 0.013 | 0.679 | 0.602 | 0.704 | 0.6 |
| M3 frozen IndicBERT v2 + SMOTE + LogReg | 0.644 +/- 0.009 | 0.660 | 0.597 | 0.668 | 0.2 |
| **M4 fine-tuned IndicBERT v2** | **0.757 +/- 0.018** | **0.763** | 0.711 | 0.780 | 23.4 |
| M5 SASN, IndicBERT v2 | 0.747 +/- 0.018 | 0.751 | 0.695 | 0.773 | 18.2 |
| M5 SASN, MuRIL (Phase 3b) | 0.716 +/- 0.021 | 0.726 | 0.680 | 0.731 | 17.3 |
| M5 SASN, XLM-R large (Phase 3b) | **fold 0 only: 0.803** (acc 0.802; EN 0.757, HI 0.827) | | | | 18.5 per fold |

On fold 0 the others scored M4 0.774, M5 0.760, M5-MuRIL 0.727, so XLM-R large looks clearly stronger, but one fold is
not a CV result. Chosen model so far (rule: highest mean CV macro-F1 of M1-M5): **M4**, copied to `models/final/`
(git-ignored). M4 on the fixed tests, macro-F1 [95% bootstrap CI]: en_test 0.744 [0.68-0.80]; hi_translated 0.687
[0.62-0.74]; hi_synthetic 0.850 [0.81-0.89]; hi_pilot 0.864 [0.77-0.94]; bn_translated 0.673 [0.61-0.73];
bn_synthetic 0.766 [0.72-0.81]; bn_pilot 0.727 [0.61-0.82]. Transfer table (M5 on A/B/C), sarcasm ablation and
figures: `outputs/final/results.md`.

## Interrupted / not done

* **XLM-R large CV**: fold 0 finished and saved; stopped during fold 1. No partial checkpoint existed (CV keeps the
  best weights in memory and writes a fold only when it is finished), so nothing was deleted.
* **mDeBERTa-v3**: not run. Its tokenizer cannot be loaded with transformers 5.20 (the SentencePiece file is read as a
  tiktoken file; `tiktoken`, `use_fast=False` and the DebertaV2 classes all fail). `tiktoken` was uninstalled again.
* Phase 3b steps 2-5 (sweep, ensembles, class-prior offsets, Bengali translate-test), Phases 4-7: not started.
* `data/youtube/labelling/label_sumukh.xlsx` has your labels in progress: never staged or committed by Claude.

## Next steps, in order

1. **Finish XLM-R large CV** from fold 1 (about 4 x 18.5 min on the RTX 5050).
2. **Phase 3b time budget:** skip the hyperparameter sweep. Run MuRIL/mDeBERTa only if XLM-R large's mean CV
   macro-F1 is below 0.78 (MuRIL is already done: 0.716; mDeBERTa is blocked, see above). Cheap optional steps on saved
   out-of-fold probabilities: class-prior offsets (`offsets_cv("M5-xlmrL")`, cross-fitted) and keep them only if they
   gain >= 0.005.
3. **M4 vs M5 on configuration D**, once `data/youtube/youtube_hindi_stance.csv` exists: rerun CV (it goes to
   `outputs/final/cv_D/` automatically) and apply the decision rule below. For a like-for-like head comparison on
   XLM-R large, add one line to `VARIANTS` in `src/experiments.py`: `"M4-xlmrL": ("M4", "xlm-roberta-large", <same
   settings as M5-xlmrL>)`.
4. **CPU timing** of the chosen model on 1,000 rows (the Hugging Face Space runs on CPU; XLM-R large has about twice
   the parameters of the base encoders), plus model size, before committing to it for deployment.
5. Small code change before the final retrain: `report()` picks among M1-M5 only and `run_full()` trains the default
   encoder; let both accept a variant tag (e.g. `M5-xlmrL`) if a variant wins.
6. Then Phase 4 (`predict_file.py`), 5 (Space; STOP before creating any Hugging Face repo), 6 (paper, diagram, README),
   7 (fresh-clone checks).

## Model choice rule (replaces the earlier M4-vs-M5 rule; set 2026-12-02)

* Candidates: every finished 5-fold CV variant on pool C (M1-M5, M5-muril, M5-xlmrL). No M4-xlmrL CV (no time);
  mDeBERTa skipped (tokenizer blocked).
* Choose the highest mean CV macro-F1.
* Tie-break: if an M5 (sarcasm-aware) variant is within one standard deviation of the best variant AND at least as
  accurate on the sarcastic rows of the out-of-fold predictions (the 74 HI-SYN sarcasm rows of pool C), choose that
  M5 variant, because the instructor asked for sarcasm layers.
* `src/experiments.py report` applies this rule (`choose()`), and writes all means +/- std, the sarcastic-row scores
  and the rule that decided to `outputs/final/results.md/.json`. Test sets are never used for the choice.
* The model choice stays from pool C. The chosen model is retrained once on the full pool of the best configuration:
  C now, D (no new CV) once `data/youtube/youtube_hindi_stance.csv` exists, then evaluated once on every fixed test set.

## Commands to resume (PowerShell, in C:\Users\gupta\Desktop\NLP)

```powershell
$env:HF_HUB_OFFLINE = "1"                                     # optional: all encoders are already cached
python -u src/experiments.py cv3b M5-xlmrL                    # resumes at fold 1, prints the summary at the end
python src/experiments.py cv3b M1 M2 M3 M4 M5 M5-muril M5-xlmrL   # summary only: every finished fold is skipped
```

When the YouTube labels exist:

```powershell
python src/merge_labels.py                  # -> data/youtube/youtube_hindi_stance.csv (validates the workbook first)
python -u src/experiments.py cv             # M1-M5 on pool D -> outputs/final/cv_D/
python -u src/experiments.py full           # M5 on A-D + M4 on D, all fixed test sets incl. hi_youtube
python src/experiments.py report            # chosen model, CIs, figures -> outputs/final/results.md
```

Resuming is safe: a finished fold file is reused only if it was made on the same pool, with the same held-out size and
the same settings; otherwise the run stops and says which file to move away (`python src/experiments.py --check` tests
this).
