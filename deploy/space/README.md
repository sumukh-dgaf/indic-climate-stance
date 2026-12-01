---
title: Climate Stance Hindi Bengali
emoji: 🌍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
python_version: "3.10"
app_file: app.py
pinned: false
---

# Stance toward "Climate change and global warming is a serious concern."

CSET346 NLP course project, Bennett University (group 25). Classifies a Hindi or Bengali (or English / Romanised)
comment as **Favour**, **Against** or **None**.

* Trained on English + Hindi data only; **Bengali predictions are zero-shot cross-lingual transfer**.
* Model and results: see the GitHub repository (sumukh-dgaf/indic-climate-stance), `outputs/final/results.md`.
* Tabs: single comment; CSV file (`Id,text` in -> `Id,label` out, every row, same order); API usage.
* Research prototype: test sets are proxies (machine-translated, synthetic, team pilot); not validated on real
  social-media data at scale. Do not use it to make decisions about people.
