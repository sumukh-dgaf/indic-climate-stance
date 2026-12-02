# Viva preparation

CSET346 NLP, group 25, Dr. Supriya Chanda. Every number below is copied from a saved file: `outputs/final/results.json`
(and `results.md`), `configs/final_model.json`, `outputs/youtube_dataset_stats.json`, `data/youtube/collection_stats.json`,
`data/synthetic/generation_stats.json`, `data/review/review_stats.json`, `deploy/share_test.json`, `deploy/cli_test.txt`,
`outputs/final/cpu_benchmark.json`. If a number is not there, say "not measured".

## Final evaluation: the numbers to know

* **Task:** stance toward "Climate change and global warming is a serious concern." (Favour / Against / None),
  macro-F1. Train on English + Hindi only; Bengali is zero-shot (never in training, validation, SMOTE or model choice).
* **Data:** training pool D = 5,660 rows (English 2,059, NLLB Hindi translations 2,059, Gemini synthetic Hindi 1,156,
  YouTube Hindi 386). 7,571 labelled rows in total (Favour 3,108, Against 1,415, None 3,048); English 2,408, Hindi 4,439,
  Bengali 724. YouTube: 40 videos -> 5,727 comments -> 1,864 Hindi after filters -> 500 labelled by one annotator
  (Favour 213, Against 40, None 247; 25.2% sarcastic; self-consistency on 25 hidden repeats: agreement 0.80, kappa 0.67).
  Gemini: 5,180 generated, judge agreement 83.1%, 2,901 kept; team blind review of the 600 synthetic test rows: 91%
  agreement, 54 labels corrected.
* **Model choice (5-fold group CV on pool C, 5,274 rows):** M1 TF-IDF 0.671, M2 TF-IDF + SMOTE 0.671, M3 frozen
  IndicBERT v2 + SMOTE 0.644, M4 fine-tuned IndicBERT v2 0.757, M5 SASN IndicBERT v2 0.747, SASN MuRIL 0.716,
  **SASN XLM-R large 0.783 +/- 0.023 (chosen)**.
* **Final model M5-xlmrL_D** (pool D, Colab T4, 14.6 min, best epoch 4, validation macro-F1 0.768), tested once:
  en_test 0.734; hi_translated 0.726; hi_synthetic 0.871; hi_pilot 0.877; **hi_youtube 0.530 [0.41-0.66]**;
  bn_translated 0.641; bn_synthetic 0.787; bn_pilot 0.823. Matched set types: Hindi 0.825 vs zero-shot Bengali 0.750.
* **Deployment:** public link via a Cloudflare quick tunnel: 20 comments in 7.9 s, a 1,000-row file in 6.5 s, Ids in
  order; command line on the GPU: 1,000 rows in 27.1 s.

## Likely questions per member

### Sumukh Gupta (models, training, deployment)

1. *Why XLM-R large and not MuRIL or IndicBERT?* The rule was fixed before any test set was scored: highest mean 5-fold
   CV macro-F1. XLM-R large SASN had 0.783 against 0.757 (M4), 0.747 (SASN IndicBERT) and 0.716 (SASN MuRIL).
2. *Does the sarcasm branch help?* Not shown. SASN on IndicBERT v2 (0.747) did not beat plain M4 (0.757) in CV, and on
   the sarcastic synthetic rows (19 per language) the differences are inside wide intervals. The gain comes from the
   larger encoder; I report that honestly.
3. *How do you guarantee no Bengali in training?* `data.assert_no_bengali` runs on every training pool; pool D contains
   only the families EN, HI-TR, HI-SYN and HI-YT; Bengali appears only in the bn_* test sets.
4. *Why is hi_youtube only 0.530?* Real comments differ from the proxies: of its 9 Against rows, 7 were predicted None,
   and the model predicted Against once on the whole set. Its majority-class floor is 0.273.

### Neya Tripathi (dataset generation and translation)

1. *How was the synthetic data made?* Gemini (gemini-3.5-flash-lite) generated 5,180 Hindi/Bengali comments by label and
   phenomenon (sarcasm, Romanised, negation, emoji, code-mixed, ...). A different model (gemini-3.1-flash-lite) judged the
   label from the claim and comment only; disagreements were dropped (83.1% agreement); 2,901 were kept.
2. *Why translate after splitting?* So a test sentence and its translation can never be on different sides of the split
   (no leakage); a translation also shares its English sentence's group in cross-validation.
3. *Why NLLB-200 and not IndicTrans2?* IndicTrans2 is gated on Hugging Face (needs accepted terms, a token and an extra
   toolkit); `src/translate.py` falls back to NLLB-200 distilled 600M, and the model used is written into every row.

### Aaditya Goel (evaluation and error analysis)

1. *Why macro-F1?* Against is the rare class (40 of 500 YouTube comments); accuracy rewards predicting the majority.
   Majority-class floors are 0.17-0.27 macro-F1 on our test sets.
2. *How are the intervals computed?* 1,000 bootstrap resamples of the test rows (seed 42), 95% percentile interval.
   hi_youtube has only 114 rows, hence [0.41-0.66].
3. *What are the main errors?* Against -> None on real comments (hi_youtube Against F1 0.200), and Against recall on the
   translated sets: 0.46 (Hindi) -> 0.31 (Bengali).

### Kushika Mishra (live demo testing)

1. *How do you run the demo?* `python deploy/run_local.py` loads the model, starts the Gradio app and prints a public
   `https://...trycloudflare.com` link; it is live while the laptop runs it. Steps: `docs/EVALUATION_DAY.md`.
2. *What does the output guarantee?* `output_25.csv` has the header `Id,label`, one row per input row, the same Ids in the
   same order; Ids are read as text; label names can be changed (`--labels`, the web-app box, or the API argument).
3. *What if the link fails?* Restart `run_local.py` (new link), or run `python src/predict_file.py --input input.csv
   --out output_25.csv` on the laptop and hand in the file. Measured: 6.5 s for 1,000 rows through the link, 27.1 s on
   the command line.

### Eklavya Sharma (Bengali review, Hindi vs Bengali)

1. *How can a model that never saw Bengali label it?* The encoder (XLM-R large) was pretrained on many languages including
   Bengali, so Hindi and Bengali comments with the same meaning get similar representations; the stance head trained on
   English + Hindi transfers. Zero-shot Bengali: 0.641 / 0.787 / 0.823 on translated / synthetic / pilot.
2. *How big is the Hindi-Bengali gap and where?* 0.825 vs 0.750 on matched set types; largest on the translated sets
   (0.726 vs 0.641), where Against recall falls from 0.46 to 0.31.
3. *How was the Bengali synthetic test checked?* A blind review: the review sheet did not show the intended label, so the reviewer was not anchored by it; agreement
   with the intended label was 90.7% for Bengali (91% overall, 54 labels corrected in 600 rows).

---

# Archive: Milestone 1 preparation


Sumukh Gupta, S24CSEU0570. CSET346 NLP, Dr. Supriya Chanda.
Every number here is from code in this repo (`outputs/*.md`, `outputs/*.json`). If a number is not there, say "not yet measured".

**One-sentence pitch.** "Same vocabulary, different stance, and the training data is in the wrong language: this is a
cross-lingual transfer problem, so I measured the data honestly, built baselines with a floor, and designed a target-aware
multilingual transformer for Milestone 2."

---

## A. The instructor's questions

**1. What is stance detection?**
Deciding whether a text is in favour of, against, or neutral toward a *target*. The target is usually not in the text.
It is not sentiment: "Coal plants are a disaster" is negative in tone and *Favour* of the claim that climate change is serious.

**2. What is the claim?**
"Climate change and global warming is a serious concern." Every comment is judged relative to this sentence.

**3. What are Favour, Against and None?**
Favour: agrees it is a serious concern. Against: disagrees, minimises or denies it. None: neutral, unrelated or no clear
stance (so None mixes three things: neutral, off-topic and ambiguous).

**4. What makes the task hard?**
The label depends on a claim that never appears; the same words appear in Favour and Against; stance is often implicit;
and None is heterogeneous. On top: Hindi/Bengali script and spelling variation, Romanised text, code-mixing, sarcasm,
and **no in-language training data**.

**5. What linguistic challenges arise in Hindi/Bengali social media?**
* Three writing systems for one language: Devanagari/Bengali script, **Romanised** (`global warming sab jhooth hai`),
  and mixed with English (`Climate change का scam बंद करो`).
* **Spelling variation**: no standard Romanisation, so one word has many spellings. Measured: hapax rate (share of vocabulary
  types seen exactly once) is 54.3% on the English set and 68.4% on the pilot.
* Unicode traps: nukta has two encodings (NFC first); repetition collapse works on code points (`नहीीीीी` -> `नहीी`); Python's
  `\w` splits Hindi words at vowel signs, so we use an Indic-aware token pattern.
* Negation and sarcasm flip stance while the keywords stay (`इस ठंड में तो धरती और गरम हो रही है 😂` is Against).

**6. Why is this NOT simple text classification?** (say these four, in this order)
1. **The label is defined relative to an external claim that never appears in the comment.** "Cold wave in Delhi" is
   Against only because the claim is about warming.
2. **Favour and Against share vocabulary and differ only by negation, sarcasm or framing.** Measured: 58.9% of the
   vocabulary of Against sentences also occurs in Favour sentences. "Global warming is a hoax" and "Don't tell me global
   warming is a hoax" use the same words.
3. **Stance is often implicit and needs world knowledge.** "Our village well dried up in May" is Favour with no climate word
   in it. A keyword model cannot get this.
4. **None is not a topic, it is a junk drawer**: neutral, off-topic ("first comment") and ambiguous together.
   Plus an extra reason for this project: **train in English, test in Hindi/Bengali**, so even a perfect English classifier
   is evaluated out of language.

**7. What has already been done?**
SemEval-2016 Task 6 (the three-label formulation, with a climate target); GWSD (news sentences about global warming,
8 annotators each); ClimaConvo (climate tweets, but the repo gives IDs only); CASE@EACL 2024 (a climate-activism shared task;
the HAMiSoN-Ensemble entry combined RoBERTa + Llama 2 + multi-task learning and found that adding external data did NOT
help RoBERTa or Llama 2); MultiClimate (YouTube transcripts, multimodal); Dhoroni (Bangla news, BanglaBERT F1 0.308); Swami et al.
(Romanised Hindi stance, but on demonetisation, 58.7% accuracy); and AISoMe participants (translate-train with MuRIL/XLM-R,
official macro-F1 0.42-0.53).

**8. What did I discover from the data?**
* **Against is rare**: 26 of 564 SemEval climate tweets (4.6%), 14.3% of the 2,408-row English set.
* **215 of the 2,300 raw GWSD sentences (9.3%) have no annotator majority** (measured by our script on the raw file); 13
  were removed by deduplication, so 202 survive in our merged file, are dropped from training/evaluation and saved
  separately. It is a measured indication of annotator disagreement and task difficulty.
* **No existing resource matches target + language + domain** (gap table in `data/DATASET_INVENTORY.md`).
* **ClimaConvo is unusable as distributed**: 15,309 rows, tweet IDs only.
* **Label names lie across targets**: Swami's FAVOR means "favours demonetisation".
* Collection artefacts: 21 SemEval Favour tweets carry one conference hashtag (#CFCC15), so English CV is optimistic.
* A TF-IDF model trained on English scores macro-F1 0.341 on the Indic pilot and predicts "None" for 131 of 150 comments:
  almost no shared features (pilot = development only).

**9. Limitations of existing approaches?**
English-only or news-only target-correct data; the one Hindi stance corpus has the wrong target; text not distributable
(ClimaConvo); large validation-to-test drop in the shared task (0.65-0.68 -> 0.42-0.53); minority class recovered worst;
fine-tuned models are not guaranteed to beat zero-shot LLMs.

**10. My proposed idea?**
Target-aware (`claim [SEP] comment`) fine-tuning of MuRIL, with class-weighted loss and macro-F1 selection, comparing
zero-shot transfer from English to translate-train (IndicTrans2/NLLB) and English + translated data, evaluated per
phenomenon, behind a measured TF-IDF baseline and a majority floor.

**11. Why do I believe it may work?**
IndicXNLI: MuRIL beats XLM-R/mBERT/IndicBERT on Indic languages and English + Indic training works best. The
`claim [SEP] comment` input lets the model attend to the claim. I do NOT claim that more English data helps: in
CASE@EACL 2024 HAMiSoN-Ensemble, external data worsened RoBERTa and Llama 2, so the English training mix is an ablation
in Milestone 2. I will not promise a number: the peer evidence says test scores can be far below validation.

**12. What have I implemented?**
Loader with validation gate (`data.py`), preprocessing + script ID (`preprocess.py`), EDA (`eda.py`), TF-IDF baselines
(`baseline.py`), transformer fine-tuning and predictor (`train_transformer.py`, `predict.py`: written, **not trained**),
external-data fetcher, a 150-row synthetic pilot corpus, and each module self-checks with asserts.

**13. What did I learn from the initial experiments?** (English merged, 5-fold CV, macro-F1)

| setting | macro-F1 |
|---|---|
| majority-class floor | **0.200** |
| word 1-2 grams, LogReg | 0.588 |
| char_wb 2-5, LogReg | 0.605 |
| word + char, LogReg (best) | **0.613 +- 0.025** |
| word + char, LinearSVC | 0.590 |
| best config, no class weights | 0.558 |

* Char n-grams beat word n-grams, and combining is best: modest but consistent.
* Class weighting: macro-F1 0.558 -> 0.613 and **Against recall 0.25 -> 0.54**.
* Biggest error: **None predicted as Favour (286 sentences)**: factual climate statements ("sea level rise is predicted to
  threaten Florida") have no opinion marker but sound pro-concern. This is the implicit-stance problem in miniature.
* 69 Against sentences were called None.
* **Pilot results are development only.** Pilot CV 0.57-0.58; English -> pilot 0.341 (floor 0.167).

---

## B. Likely follow-ups

**Why MuRIL over XLM-R?**
IndicXNLI (Aggarwal et al. 2022) reports MuRIL consistently ahead of XLM-R, mBERT and IndicBERT across Indic languages;
XLM-R wins only in the English-evaluation setup. The authors attribute MuRIL's advantage to model size, Indic-specific
pretraining data, an MLM + TLM objective mix and transliterated pretraining data; the MuRIL paper itself says it uses
translated and transliterated document pairs and handles Latin-script test data, which is relevant to Romanised text.
Caveat I should volunteer: that is evidence from an NLI task, not stance. I keep XLM-R as a flagged comparison. (A competing team's XLM-R run scored
above their MuRIL runs, but their README says the runs differ in split, seed and learning rate, so it is not a controlled
comparison.)

**Why not IndicBERT?**
Same paper: it underperforms even mBERT, attributed to its small size. It stays selectable as a flag for completeness.

**Why macro-F1 and not accuracy?**
Accuracy rewards predicting the big classes. The majority-class floor has 42.9% accuracy but macro-F1 of **0.200**.
Macro-F1 averages per-class F1 with equal weight, so the rare Against class (14%) counts as much as the others, and
the task asks for exactly that.

**Why class weights?**
Same model, only the weights changed: macro-F1 0.558 -> 0.613, Against recall 0.25 -> 0.54. Unweighted training minimises
overall error, which is dominated by Favour and None.

**Why character n-grams?**
Measured hapax rate: 54% (English), 68% (pilot). Most word types are seen once, so word features have no statistics.
`char_wb` 2-5 grams share sub-strings across spellings (`jhooth/jhuth`, `sarkar/sarkaar`) and work on Romanised and
code-mixed text without a tokeniser. Measured: char 0.605 vs word 0.588, combined 0.613.

**How will you handle code-mixing?**
(1) Subword encoders pretrained on Indic + English (MuRIL), (2) char n-grams in the baseline, (3) script ID to route and
to slice evaluation, (4) optional transliteration of Romanised text to native script, (5) unlabelled domain-adaptive
pretraining on the Swami corpus. The pilot has 22 code-mixed and 22 Romanised rows to check this.

**How will you handle implicit stance?**
It cannot be solved by keywords. The pair input gives the model the claim; pretrained encoders bring world knowledge
(drought, glaciers, floods); I will report accuracy on the pilot's `implicit` slice separately instead of hiding it in an
average. Honest expectation: this will remain the weakest slice.

**Why can't the demonetisation corpus be used as climate training data?**
Different target. Its FAVOR means "favours demonetisation". Training on it would teach "praises a government policy" as
climate-Favour. It is a textbook cross-target mismatch, kept in a separate file for methodology and unlabelled pretraining.

**Why not just use the Dhoroni data for Bengali?**
It is Bengali, and its Positive label ("supports climate change as a real and pressing issue") is close to our claim, but
it is long news articles (median 331 words) and Neutral/Negative are 21% and 6%. Domain gap; it is a transfer and
domain-adaptation candidate, not comments.

**Why not use ClimaConvo?**
15,309 rows but IDs and labels only; text requires the paid X API.

**What is translate-train vs zero-shot?**
Zero-shot: fine-tune on English, test directly on Hindi/Bengali (no translation noise, no in-language supervision).
Translate-train: machine-translate English training data to Hindi/Bengali and train on it (in-language supervision, but
translation noise and loss of social-media register). Plan: compare both and their union.

**Your pilot set is synthetic. Why trust anything on it?**
I don't use it for performance claims. It checks that the pipeline handles Devanagari, Bengali, Romanised and
code-mixed text, and organises error analysis by phenomenon. It was written by the team (drafted with LLM assistance)
because the official data was not in hand; numbers on it are labelled development only.

**Aren't English CV scores optimistic?**
Yes, and I say so: no document ids (sentences from one article may straddle folds), 21 tweets share one hashtag, and the
set mixes news and tweets. A competing team's validation was 0.65-0.68 vs official 0.42-0.53.

**Didn't CASE 2024 show that external data helps?**
No, the opposite for the parts I checked. HAMiSoN-Ensemble added external data (SemEval climate to RoBERTa, all SemEval
topics to Llama 2, OLID to the multi-task model): performance improved only for the multi-task model and worsened for
RoBERTa and Llama 2; they concluded it "did not improve the performance". So the extra-English-data question is open, and
I treat it as an ablation, not an assumption.

**Why drop the 202 tie rows rather than assign them a label?**
No annotator majority means no defensible gold label (215 of 2,300 raw GWSD sentences, 9.3%; 202 survive our deduplication). They are kept in a separate file and reported as evidence of
ambiguity, not as missing data.

**What is the loader gotcha?**
`pandas.read_csv` converts the literal string "None" to NaN. One of our classes is "None", so a naive read silently deletes
a third of the data. Fix: `keep_default_na=False`; regression assert in `src/data.py`.

**Did you use another team's work?**
We found a competing AISoMe team's repository and used **only the scores it reports**, cited by name. No code, data
or methodology was copied.

**What is the single biggest risk?**
The gap between validation and the real hidden test; mitigation is evaluating per phenomenon, never tuning on the
pilot, and reporting the zero-shot baseline alongside.
