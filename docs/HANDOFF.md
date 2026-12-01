# Handoff: final system, 2026-12-01 (evening)

All numbers are read from saved files: `outputs/final/results.json` (CV, transfer, final tests),
`outputs/youtube_dataset_stats.json`, `outputs/final/cpu_benchmark.json`, `deploy/local_test.json`. Round 2 is preserved
as git tag `round2-final`.

## Done

* **Data:** training pool D = 5,660 rows, English + Hindi only (EN 2,059, HI-TR 2,059, HI-SYN 1,156, HI-YT 386). YouTube:
  500 comments labelled by Sumukh (Favour 213, Against 40, None 247; 25.2% sarcastic; self-consistency on 25 hidden
  repeats: agreement 0.80, kappa 0.67). Off-topic Hindi comments were first marked Discard and relabelled None; no rows
  discarded. Held-out YouTube test: 114 comments from 9 whole videos (Favour 26, Against 9, None 79).
* **Model choice (rule fixed before testing):** every finished 5-fold CV variant on pool C; highest mean CV macro-F1, with
  an M5 tie-break (within one std of the best and at least as accurate on sarcastic out-of-fold rows). Winner:
  **M5-xlmrL** (SASN on XLM-R large), CV macro-F1 0.783 +/- 0.023 (M4 0.757, M5-IndicBERT 0.747, M5-MuRIL 0.716,
  M1 0.671). mDeBERTa skipped (tokenizer cannot load in transformers 5.20).
* **Final model: M5-xlmrL_D**, retrained once on pool D on a Colab T4 (14.6 min, best val macro-F1 0.768 at epoch 4,
  same settings as the CV), in `models/final/`. Evaluated once: en 0.734; hi_translated 0.726; hi_synthetic 0.871;
  hi_pilot 0.877; **hi_youtube 0.530 [0.41-0.66]** (Against F1 0.20 on 9 rows); bn_translated 0.641; bn_synthetic
  0.787; bn_pilot 0.823 (Bengali zero-shot). Pool-C model on hi_youtube, for the paper only: 0.506 [0.38-0.62].
* **Outputs:** `outputs/final/results.md` (+ figures), transfer table A-D (A/B have no hi_youtube: their models were not
  kept), `docs/Technical_Paper.docx/.pdf` (5 pages, Word count), `docs/architecture.png/.svg`, `outputs/Final_Deck.pptx`
  (10 slides), README with generated results and a Deployment section.
* **Prediction file:** `python src/predict_file.py --input input.csv --out output_25.csv` (Id,label; every row; same order).
* **Local app:** `python deploy/run_local.py` loads the final model on the GPU (14.4 s). End-to-end test on the local URL:
  20 comments in 3.5 s, a 1,000-row input.csv in 4.8 s, output Ids and order correct (`deploy/local_test.json`).
* **CPU benchmark** (pool-C final model, same architecture and size as D): 1,000 rows 167 s (24 threads), 623 s
  (2 threads); dynamic int8 rejected (macro-F1 drop 0.12 on Hindi and Bengali).

## Blocked: needs Sumukh

1. **Public share link.** Gradio could not create it: **Windows Defender detected and blocked Gradio's tunnel binary**
   `%USERPROFILE%\.cache\huggingface\gradio\frpc\frpc_windows_amd64_v0.3` (detection 2026-12-01 21:52:25). This is a
   security decision, so nothing was changed. Options:
   * (a) In Windows Security > Virus & threat protection > Protection history, find that item and choose *Allow*; then
     `python deploy/run_local.py` and `python deploy/test_share.py` (writes `deploy/share_test.json`, which the paper reads).
   * (b) Use a different free tunnel (e.g. a Cloudflare quick tunnel) - needs a new executable; not set up.
   * (c) Demo on the same Wi-Fi only (no public link).
2. **Hugging Face model repo.** Not logged in yet. After `huggingface-cli login`: `python deploy/upload_model.py`
   (creates `<account>/indic-climate-stance-sasn-xlmr`, public, CC-BY-NC-4.0; refuses anything but M5-xlmrL_D), then
   `python src/make_paper.py` to add the link to the paper.
3. **Contributions:** member roles in `docs/CONTRIBUTIONS.md` are for Sumukh to confirm.

## Next steps (after the above)

* Phase 7: fresh clone to a temp folder, install requirements, run every `--check`, run `predict_file.py` on a fake
  input; git status clean; requirements checklist mapped to files/links.

## Commands

```powershell
python deploy/run_local.py                         # web app + API (public link once frpc is allowed)
python deploy/test_share.py                        # end-to-end test of the public link
python deploy/test_share.py --url http://127.0.0.1:7860/   # same test on the local URL
python deploy/upload_model.py                      # after huggingface-cli login
python src/experiments.py report; python src/make_paper.py; python src/make_deck.py   # regenerate results/paper/deck
git checkout -- outputs/Milestone1_Sumukh_S24CSEU0570.pptx outputs/Round2_Deck.pptx  # make_deck rebuilds these unchanged
```
