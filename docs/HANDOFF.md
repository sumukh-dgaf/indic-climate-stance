# Handoff: final submission, 2026-12-02

Everything for the final submission is built and committed. Numbers are read from saved files
(`outputs/final/results.json`, `configs/final_model.json`, `deploy/share_test.json`, `deploy/cli_test.txt`,
`outputs/final/cpu_benchmark.json`); Round 2 is preserved as git tag `round2-final`.

## State

* **Final model:** `M5-xlmrL_D` (SASN on XLM-R large, pool D, Colab T4). Weights: not in git;
  https://drive.google.com/drive/folders/1OO5c3fUtgazUIDcv93FlabehMjsvXi_7?usp=sharing (view-only; the model is in the
  subfolder `final_D/models/M5-xlmrL_D/`). Locally in `models/final/`; scripts also accept `models/M5-xlmrL_D/`.
  Configuration: `configs/final_model.json`; model card: `docs/MODEL_CARD.md` (both from `python src/make_model_docs.py`).
* **Deployment:** `python deploy/run_local.py` starts the Gradio app (web + API) and a free Cloudflare quick tunnel
  (`cloudflared ... --protocol http2`: QUIC/UDP is blocked on this network). Gradio's own share link is not used: Windows
  Defender blocks its tunnel program, and no security setting was changed. Tested through the public link: 20 comments
  in 7.9 s, 1,000 rows in 6.5 s, Ids in order (`deploy/share_test.json`). Command line: 1,000 rows in 27.1 s on the GPU.
* **Documents:** `docs/Technical_Paper.pdf` (5 pages by Word's count), `docs/Final_Progress_Report.pdf` (2 pages),
  `outputs/Final_Deck.pptx` (10 slides), `docs/architecture.png`, `docs/EVALUATION_DAY.md`, `docs/VIVA_PREP.md`,
  README, `docs/CONTRIBUTIONS.md`.

## Regenerate

```powershell
python src/experiments.py report      # results.json/.md, figures, README results table
python src/make_model_docs.py         # configs/final_model.json, docs/MODEL_CARD.md
python src/make_paper.py              # docs/Technical_Paper.docx/.pdf (checks <= 6 pages with Word)
python src/make_report.py --final     # docs/Final_Progress_Report.docx/.pdf (exactly 2 pages)
python src/make_deck.py               # outputs/Final_Deck.pptx (also rebuilds the older decks; restore them:)
git checkout -- outputs/Milestone1_Sumukh_S24CSEU0570.pptx outputs/Round2_Deck.pptx outputs/fig_r2_class_distribution.png
```

## Not done / open

* The web UI has been checked over HTTP and through its API, not by eye on a phone: do that before the evaluation
  (`docs/EVALUATION_DAY.md`).
* Hugging Face hosting was dropped (Drive link instead); `deploy/upload_model.py` and `deploy/build_space.py` remain
  but are not part of the submission path.
