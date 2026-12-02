"""Technical paper (max 6 A4 pages) -> docs/Technical_Paper.docx and .pdf (PDF via Microsoft Word when available).

Every number is read from saved outputs: outputs/final/results.json and cv/pool.json, cpu_benchmark.json (if present),
data/synthetic/generation_stats.json, data/review/review_stats.json, data/youtube/collection_stats.json, and the data
files through src/data.py. Nothing is typed by hand. Run: python src/make_paper.py   Self-check: --check
"""
import json
import os
import sys

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import LABELS, POOL_CONFIGS, best_config, load_youtube, test_sets, training_pool, youtube_available  # noqa: E402
from make_model_docs import MODEL_LINK_TEXT  # noqa: E402
from make_report import table, word_pages  # noqa: E402

OUT = "docs/Technical_Paper.docx"
SHORT = {"M3": "Frozen IndicBERT v2 + SMOTE", "M5": "SASN, IndicBERT v2", "M5-muril": "SASN, MuRIL",
         "M5-xlmrL": "SASN, XLM-R large"}  # table labels; the full names are in results.md
NAVY = RGBColor(0x1F, 0x2A, 0x44)
TEAM = ("Sumukh Gupta (S24CSEU0570), Neya Tripathi (S24CSEU0609), Aaditya Goel (S24CSEU0614), Kushika Mishra "
        "(S24CSEU0652), Eklavya Sharma (S24CSEU0798)")
REFS = [
    "Mohammad, S., Kiritchenko, S., Sobhani, P., Zhu, X., Cherry, C. (2016). SemEval-2016 Task 6: Detecting Stance in Tweets. SemEval-2016, 31-41.",
    "Luo, Y., Card, D., Jurafsky, D. (2020). Detecting Stance in Media On Global Warming. Findings of EMNLP 2020, 3296-3315.",
    "AlDayel, A., Magdy, W. (2021). Stance Detection on Social Media: State of the Art and Trends. Information Processing & Management 58(4), 102597.",
    "Conneau, A. et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL 2020, 8440-8451.",
    "Doddapaneni, S., Aralikatte, R., Ramesh, G., Goyal, S., Khapra, M. M., Kunchukuttan, A., Kumar, P. (2023). Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages. ACL 2023, 12402-12426.",
    "Khanuja, S. et al. (2021). MuRIL: Multilingual Representations for Indian Languages. arXiv:2103.10730.",
    "NLLB Team, Costa-jussa, M. R. et al. (2022). No Language Left Behind: Scaling Human-Centered Machine Translation. arXiv:2207.04672.",
    "Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. JAIR 16, 321-357.",
    "Swami, S., Khandelwal, A., Singh, V., Akhtar, S. S., Shrivastava, M. (2018). An English-Hindi Code-Mixed Corpus: Stance Annotation and Baseline System. arXiv:1805.11868.",
    "Wasi, A. T., Faisal, W., Ahmad, T., Rahman, A., Islam, M. R. (2024). Dhoroni: Exploring Bengali Climate Change and Environmental Views with a Multi-Perspective News Dataset and NLP. arXiv:2410.17225.",
    "Aggarwal, D., Gupta, V., Kunchukuttan, A. (2022). IndicXNLI: Evaluating Multilingual Inference for Indian Languages. EMNLP 2022, 10994-11006.",
    "Thapa, S. et al. (2024). Stance and Hate Event Detection in Tweets Related to Climate Activism - Shared Task at CASE 2024. CASE 2024, 234-247.",
]


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def facts():
    R = load("outputs/final/results.json")
    F = {"R": R, "gen": load("data/synthetic/generation_stats.json"), "rev": load("data/review/review_stats.json"),
         "yt": load("data/youtube/collection_stats.json"), "bench": load("outputs/final/cpu_benchmark.json"),
         "pool": training_pool(best_config()), "cfg": best_config(), "tests": test_sets(), "youtube": youtube_available(),
         "yts": load("outputs/youtube_dataset_stats.json")}
    win = R["chosen_model"]
    F["win"], F["wcv"], F["ft"] = win, R["cv"][win], R["final_test"]
    F["yt_test_videos"] = load_youtube()[1].group_id.nunique() if F["youtube"] else 0
    F["cfgjson"] = load("configs/final_model.json")  # written by src/make_model_docs.py
    F["versions"] = dict(l.strip().split("==", 1) for l in open("requirements.txt") if "==" in l and not l.startswith("#"))
    F["cloudflared"] = cloudflared_version()
    return F


def cloudflared_version():
    import shutil
    import subprocess
    exe = shutil.which("cloudflared") or r"C:\Program Files (x86)\cloudflared\cloudflared.exe"
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=20).stdout
        return out.split()[2]  # "cloudflared version 2026.11.2 (built ...)"
    except Exception:
        return "(installed separately)"


def f3(x):
    return f"{x:.3f}"


def build(F, size):
    R, ft, gen, rev, yt, pool, tests = F["R"], F["ft"], F["gen"], F["rev"], F["yt"], F["pool"], F["tests"]
    ys = F["yts"]
    cv, win, wcv = R["cv"], F["win"], F["wcv"]
    from sasn import SARCASM_WEIGHT as SW, SETTINGS as S
    from experiments import VARIANTS
    X = VARIANTS["M5-xlmrL"][2]
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(1.7)
    sec.top_margin = sec.bottom_margin = Cm(1.5)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(size)
    st.element.rPr.rFonts.set(qn("w:cs"), "Nirmala UI")
    st.paragraph_format.space_after, st.paragraph_format.line_spacing = Pt(2.5), 1.0

    def para(text, italic=False, bold_lead=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
        p = doc.add_paragraph()
        p.alignment = align
        if bold_lead:
            p.add_run(bold_lead).bold = True
        r = p.add_run(text)
        r.italic = italic
        return p

    def head(text, level=1):
        p = doc.add_paragraph()
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(5 if level == 1 else 3), Pt(1.5)
        r = p.add_run(text)
        r.bold, r.font.size, r.font.color.rgb = True, Pt(size + (2 if level == 1 else 0.5)), NAVY

    def caption(text):
        p = doc.add_paragraph()
        p.add_run(text).italic = True
        p.runs[0].font.size = Pt(size - 1)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("Sarcasm-Aware Cross-Lingual Stance Detection on Climate Change for Hindi and Bengali Comments")
    r.bold, r.font.size, r.font.color.rgb = True, Pt(size + 5), NAVY
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t.add_run(f"Group 25: {TEAM}\nCSET346 Natural Language Processing, Bennett University. Instructor: Dr. Supriya Chanda. "
              "Code: github.com/sumukh-dgaf/indic-climate-stance").font.size = Pt(size - 1)

    # matched pairs only (translated, synthetic, pilot exist in both languages); hi_youtube is reported on its own
    hi_sets = [f"hi_{s}" for s in ("translated", "synthetic", "pilot")]
    bn_sets = [f"bn_{s}" for s in ("translated", "synthetic", "pilot")]
    mean = lambda ns: sum(ft[n]["macro_f1"] for n in ns) / len(ns)  # noqa: E731
    head("Abstract")
    para(f"We classify the stance of a comment toward the claim \"Climate change and global warming is a serious concern\" "
         f"(Favour / Against / None) in Hindi and Bengali, training only on English and Hindi so that Bengali is handled by "
         f"zero-shot cross-lingual transfer. We build a {len(pool):,}-row English + Hindi training pool from human-labelled "
         f"English news and tweets, NLLB-200 Hindi translations and Gemini-generated Hindi comments, scrape "
         f"{yt['downloaded']:,} YouTube comments with the YouTube Data API, and propose a sarcasm-aware stance network (SASN) "
         f"that adds a sarcasm branch and emoji features to a multilingual encoder. Under 5-fold group cross-validation the "
         f"chosen model, SASN on XLM-R large, reaches macro-F1 {f3(wcv['macro_f1_mean'])} +/- {f3(wcv['macro_f1_std'])} "
         f"(TF-IDF baseline {f3(cv['M1']['macro_f1_mean'])}). On the fixed test sets it scores a mean macro-F1 of "
         f"{f3(mean(hi_sets))} on Hindi and {f3(mean(bn_sets))} on zero-shot Bengali"
         + (f", but only {f3(ft['hi_youtube']['macro_f1'])} on held-out real YouTube comments, the hardest set"
            if "hi_youtube" in ft else "") + ". The model is served through a web interface and an API.")

    head("1. Introduction")
    para("Stance detection asks whether a text supports, opposes or is neutral toward a target [3]. Public stance data on "
         "climate change is English [1, 2], while the comments we must classify are Hindi and Bengali. Following the "
         "instructor's objective, the model is trained on the high-resource language (English, plus Hindi) and must "
         "generalise to the low-resource languages at test time; no Bengali text is used for training, validation, "
         "oversampling or model selection. Contributions: (i) an English + Hindi training pool and Hindi/Bengali test sets "
         "built with generative AI, web scraping and machine translation, with a documented annotation scheme; (ii) SASN, a "
         "stance network with an auxiliary sarcasm branch and emoji features; (iii) a comparison of five model families under "
         "group-aware cross-validation and a cross-lingual transfer study; (iv) a deployed web interface and API.")

    head("2. Related Work")
    para("SemEval-2016 Task 6 [1] and GWStance [2] provide English climate stance data; surveys [3] review stance methods. "
         "Multilingual encoders such as XLM-R [4], IndicBERT v2 [5] and MuRIL [6] enable cross-lingual transfer, and "
         "translate-train with NLLB-200 [7] is a common way to create target-language training data. Hindi resources include "
         "a code-mixed stance corpus [9] and IndicXNLI [11]; Dhoroni [10] covers Bengali climate news, and CASE 2024 [12] "
         "studied climate-activism stance in tweets. SMOTE [8] is the standard oversampling method for imbalanced classes.")

    head("3. Dataset")
    head("3.1 Dataset creation (generative AI, web scraping, other sources)", 2)
    para(f"Generative AI: {gen['generated']:,} Hindi/Bengali comments were generated with {gen['generator_model']} by "
         f"language, label and phenomenon quota (plain, code-mixed, Romanised, negation, sarcasm, implicit, emoji; for None "
         f"also off-topic, question, neutral fact). Filters removed {gen['removed_format_or_length']} by length, "
         f"{gen['removed_script']} by script check, {gen['removed_exact_duplicate'] + gen['removed_near_duplicate']} "
         f"duplicates, and {gen['removed_judge_disagrees']} where a second model ({gen['judge_model']}) that saw only the "
         f"claim and the comment disagreed with the intended label (agreement {100 * gen['judge_agreement_overall']:.1f}%); "
         f"{gen['kept_after_quota']:,} were kept (train {gen['split_sizes']['train']:,}, val {gen['split_sizes']['val']}, "
         f"test {gen['split_sizes']['test']}). Web scraping: {yt['downloaded']:,} top-level comments from "
         f"{yt['videos_listed']} YouTube videos were collected with the YouTube Data API v3 (no author names or channel ids "
         f"stored) and filtered to a {yt['kept']:,}-comment Hindi pool (romanised {yt['script_split']['romanised']}, "
         f"Devanagari {yt['script_split']['devanagari']}, mixed {yt['script_split']['mixed']}); "
         + (f"a {ys['total']}-comment sample (at most {ys['sample_design']['max_per_video']} per video, the pool's script mix) "
            f"was labelled: Favour {ys['per_class']['Favour']}, Against {ys['per_class']['Against']}, None "
            f"{ys['per_class']['None']}; {100 * ys['sarcasm_rate']:.1f}% sarcastic. Its comments from "
            f"{F['yt_test_videos']} whole videos form the held-out YouTube test "
            f"({len(tests['hi_youtube'])} comments); the rest join training."
            if F["youtube"] else "a 500-comment sample is being labelled and is not yet used.")
         + " Other sources: GWStance news sentences [2], SemEval-2016 climate tweets [1], NLLB-200 translations [7] of the "
         "English splits into Hindi and Bengali (after splitting), and a 150-comment team-authored pilot.")
    head("3.2 Annotation scheme (classes, guidelines, labelling method)", 2)
    para("Favour: the writer treats warming or its effects as real and worrying; Against: denies, dismisses or mocks it; "
         "None: off-topic, questions, neutral facts. Guidelines (docs/LABELLING_GUIDE.md, docs/LABELLING_GUIDE_YOUTUBE.md) "
         "fix hard cases: sarcasm is labelled by what the writer means, pollution-only comments are None, blaming the West "
         "accepts the problem (Favour). Labelling methods: GWStance uses the majority of 8 annotators (ties removed); SemEval "
         f"uses its published gold labels; the {rev['reviewed']} synthetic test rows were blind-reviewed by the team, who "
         f"agreed with the intended label on {100 * rev['agreement_with_intended']:.1f}% and corrected {rev['labels_changed']} "
         + ("labels; YouTube comments were labelled by a single annotator in a workbook showing only the text (no video, "
            f"script or model hints). {ys['self_consistency']['of_repeats']} hidden repeated items measured self-consistency: "
            f"stance agreement {ys['self_consistency']['stance_agreement']:.2f}, Cohen's kappa "
            f"{ys['self_consistency']['stance_kappa']:.2f}, sarcasm agreement {ys['self_consistency']['sarcastic_agreement']:.2f}. "
            "Off-topic Hindi comments were first marked Discard and then relabelled None, as the guide defines; no rows "
            "were discarded." if F["youtube"] else
            "labels; YouTube comments are labelled by one annotator, with hidden repeated items to measure self-consistency."))
    head("3.3 Dataset statistics", 2)
    rows = [["Data (role)", "Language", "Rows", "Favour / Against / None"]]
    cnt = lambda d: " / ".join(str(int((d.stance == l).sum())) for l in LABELS)  # noqa: E731
    for fam, name in (("EN", "English GWStance + SemEval (train)"), ("HI-TR", "NLLB translation (train)"),
                      ("HI-SYN", "Gemini synthetic (train)"), ("HI-YT", "YouTube, human-labelled (train)")):
        d = pool[pool.family == fam]
        if len(d):
            rows.append([name, d.language.iloc[0], f"{len(d):,}", cnt(d)])
    for n, d in tests.items():
        rows.append([f"{n} (test{', zero-shot' if n.startswith('bn_') else ''})", d.language.iloc[0], f"{len(d):,}", cnt(d)])
    import pandas as pd
    alld = pd.concat([pool] + list(tests.values()), ignore_index=True)
    test_n = sum(len(d) for d in tests.values())
    rows.append(["Total (training pool + test sets)", "all", f"{len(alld):,}", cnt(alld)])
    table(doc, rows, size, [6.3, 2.0, 1.8, 4.6])
    caption(f"Table 1. Training pool {F['cfg']} ({len(pool):,} rows, English + Hindi only) and fixed test sets. Synthetic "
            "test labels are human-reviewed; hi_youtube is the only real-comment test set.")
    es = F["cfgjson"]["early_stopping_split"]
    lang = alld.language.value_counts()
    para(f"In total the study uses {len(alld):,} labelled rows: Favour {int((alld.stance == 'Favour').sum()):,}, Against "
         f"{int((alld.stance == 'Against').sum()):,}, None {int((alld.stance == 'None').sum()):,}; by language English "
         f"{lang.get('en', 0):,}, Hindi {lang.get('hi', 0):,}, Bengali {lang.get('bn', 0):,} (Bengali only in test sets). "
         f"Splits: the final model trains on {es['train_rows']:,} rows of pool {F['cfg']} and early-stops on a "
         f"{es['val_rows']}-row group validation split (Favour {es['val_class_counts']['Favour']}, Against "
         f"{es['val_class_counts']['Against']}, None {es['val_class_counts']['None']}); model selection used 5-fold CV on "
         f"pool C with held-out fold sizes {', '.join(f'{x:,}' for x in R['cv_pool']['folds'])}; the fixed test sets hold "
         f"{test_n:,} rows.")
    head("3.4 Use of external data (source, purpose, how incorporated)", 2)
    para("GWStance [2] (English training; no licence file, so it is rebuilt by script and never redistributed); "
         "SemEval-2016 via TweetEval [1] (English training; licence listed as unknown, rebuilt by script); NLLB-200 "
         "distilled 600M [7] (translation; CC-BY-NC-4.0, used for non-commercial research); Gemini API (synthetic comments, "
         "labelled as LLM-generated everywhere); YouTube Data API (public comments, terms of service, no usernames); "
         "pre-trained encoders XLM-R large [4] (MIT), IndicBERT v2 [5] (MIT), MuRIL [6] (Apache-2.0).")
    head("3.5 Software, pre-trained models and LLMs used", 2)
    v = F["versions"]
    para("Software: " + ", ".join(f"{name} {v[pkg]}" for name, pkg in (
        ("PyTorch", "torch"), ("Hugging Face Transformers", "transformers"), ("scikit-learn", "scikit-learn"),
        ("imbalanced-learn (SMOTE)", "imbalanced-learn"), ("demoji", "demoji"), ("pandas", "pandas"), ("Gradio", "gradio"))
        if pkg in v) + f", cloudflared {F['cloudflared']} (public link); Google Colab with a T4 GPU for the final training "
         "run. Pre-trained models: XLM-R large [4], IndicBERT v2 [5], MuRIL [6], NLLB-200 distilled 600M [7]. LLMs: Gemini "
         f"({gen['generator_model']} to generate synthetic comments, {gen['judge_model']} as the label judge) and Claude "
         "(Anthropic) as a coding assistant.")

    head("4. Methodology")
    para("Preprocessing (one function for training and inference): Unicode NFC, HTML entities, URLs and @mentions removed, "
         "repeated characters collapsed, emoji replaced by their text descriptions (demoji), and five emoji features "
         "(count, laughing, eye-roll/smirk, angry, sad). The input is the pair (English claim, comment). SASN (Fig. 1) pools "
         "the encoder output ([CLS] concatenated with the token mean); a sarcasm branch (Linear-GELU-Dropout-Linear-GELU) "
         "feeds a sarcasm probability and its hidden layer; emoji features are projected; the fused vector goes to a stance "
         f"head. Loss = class-weighted cross-entropy + {SW} x binary cross-entropy on sarcasm, masked to rows that carry a "
         "sarcasm label (synthetic phenomenon tags; YouTube sarcasm labels). SMOTE [8] interpolates feature vectors and cannot "
         "create text, so it is used only with TF-IDF (M2) and frozen embeddings (M3); fine-tuned models use class weights.")
    doc.add_picture("docs/architecture.png", width=Cm(14.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption("Figure 1. SASN architecture; the dashed box holds training-only components.")

    head("5. Experiments")
    para(f"Models: M1 TF-IDF + logistic regression (class weights); M2 TF-IDF + SMOTE; M3 frozen IndicBERT v2 + SMOTE; "
         f"M4 fine-tuned IndicBERT v2; M5 SASN with IndicBERT v2, MuRIL or XLM-R large. Evaluation: 5-fold "
         f"StratifiedGroupKFold (seed 42) over pool C, where a sentence and its translation share a group (fold sizes "
         f"{', '.join(str(x) for x in R['cv_pool']['folds'])}); early stopping on 10% of each fold's training part; macro-F1 "
         f"as the metric. Fine-tuning: AdamW, {S['epochs']} epochs max, {S['warmup']:.0%} warmup, weight decay "
         f"{S['weight_decay']}, max length {S['max_len']}, mixed precision, seed {S['seed']}; learning rate {S['lr']:g} and "
         f"batch {S['batch']} for base encoders, {X['lr']:g} with an effective batch of {X['batch'] * X['grad_accum']} for "
         "XLM-R large. "
         "Model choice: highest mean CV macro-F1 over all variants; an M5 variant within one standard deviation of the best "
         "and at least as accurate on the sarcastic out-of-fold rows would win a tie. Test sets are never used for the "
         "choice. The chosen model is retrained on the full pool and evaluated once, with 1,000-resample bootstrap 95% "
         "confidence intervals. The transfer study trains SASN (IndicBERT v2) on configurations "
         + ", ".join(f"{c} ({'+'.join(v)})" for c, v in POOL_CONFIGS.items() if c in R["transfer"]) + ".")

    head("6. Results")
    rows = [["Model", "macro-F1 (mean +/- std)", "accuracy", "EN rows", "HI rows", "sarcastic rows acc."]]
    for k, v in cv.items():
        sa = R["cv_sarcasm_oof"].get(k)
        rows.append([f"{k}: {SHORT.get(k, v['name'].split(' (')[0].split(':')[0])}", f"{f3(v['macro_f1_mean'])} +/- {f3(v['macro_f1_std'])}",
                     f3(v["accuracy_mean"]), f3(v["by_language_mean"]["en"]), f3(v["by_language_mean"]["hi"]),
                     f"{f3(sa['accuracy'])} (n={sa['n']})" if sa else "-"])
    table(doc, rows, size, [5.6, 3.2, 1.7, 1.5, 1.5, 2.6])
    caption(f"Table 2. 5-fold group cross-validation on pool C. Chosen: {win} ({R['choice_rule']}).")
    tr = R["transfer"]
    cols = R["transfer_cols"]
    rows = [["Train config"] + cols] + [[f"{c}: {'+'.join(POOL_CONFIGS[c])}"] + [f3(tr[c][n]) if n in tr[c] else "-" for n in cols] for c in tr]
    table(doc, rows, size - 0.5, [3.6] + [1.85] * len(cols))
    caption("Table 3. Cross-lingual transfer: SASN (IndicBERT v2) trained once per configuration, macro-F1; bn_* columns "
            "are zero-shot (no Bengali training data).")
    rows = [["Test set", "n", "macro-F1 [95% CI]", "accuracy", "majority floor"]]
    for n, v in ft.items():
        rows.append([n + (" (zero-shot)" if n.startswith("bn_") else ""), str(v["n"]),
                     f"{f3(v['macro_f1'])} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}]", f3(v["accuracy"]), f3(v["floor_macro_f1"])])
    table(doc, rows, size, [4.6, 1.4, 4.0, 2.0, 2.4])
    caption(f"Table 4. Final model {R['final_tag']} on the fixed test sets (evaluated once).")
    gain = wcv["macro_f1_mean"] - cv["M4"]["macro_f1_mean"]
    para(f"The fine-tuned encoders beat the TF-IDF and frozen-embedding baselines by a wide margin, SMOTE did not improve "
         f"on class weights (M2 {f3(cv['M2']['macro_f1_mean'])} vs M1 {f3(cv['M1']['macro_f1_mean'])}), and XLM-R large "
         f"added {gain:+.3f} macro-F1 over M4. English-only training already transfers to Bengali (Table 3, row A); adding "
         "Hindi translations helps the translated sets, and adding synthetic Hindi comments helps the comment-style sets in "
         "both languages, including zero-shot Bengali, while lowering the translated sets.")
    if "hi_youtube" in ft:
        y, cd = ft["hi_youtube"], R["youtube_pool_c_vs_d"]
        sup = {l: y["per_class"][l]["support"] for l in LABELS}
        para(f"Real comments are much harder: on hi_youtube (n={y['n']}; Favour {sup['Favour']}, Against {sup['Against']}, "
             f"None {sup['None']}) the final model reaches macro-F1 {f3(y['macro_f1'])} [{y['ci95'][0]:.2f}-{y['ci95'][1]:.2f}] "
             f"against {f3(ft['hi_synthetic']['macro_f1'])} on the synthetic Hindi test; Against F1 is "
             f"{f3(y['per_class']['Against']['f1'])} with {sup['Against']} Against rows and "
             f"{y['predicted_counts']['Against']} Against prediction(s). For comparison only (the final model was fixed before "
             f"testing), the same architecture trained on pool C without YouTube comments scores {f3(cd['C']['macro_f1'])} "
             f"[{cd['C']['ci95'][0]:.2f}-{cd['C']['ci95'][1]:.2f}] on this set; the intervals overlap.")

    head("7. Error Analysis")
    ph = lambda n: ft[n].get("accuracy_by_phenomenon", {})  # noqa: E731
    low = lambda n: sorted(ph(n).items(), key=lambda kv: kv[1]["accuracy"])[:3]  # noqa: E731
    ab = R["ablation_sarcasm"]
    para("Phenomena (synthetic tests, accuracy): Hindi weakest "
         + ", ".join(f"{k} {v['accuracy']:.2f} (n={v['n']})" for k, v in low("hi_synthetic")) + "; Bengali weakest "
         + ", ".join(f"{k} {v['accuracy']:.2f} (n={v['n']})" for k, v in low("bn_synthetic"))
         + f". Romanised comments: Hindi {ph('hi_synthetic')['roman']['accuracy']:.2f}, Bengali "
         f"{ph('bn_synthetic')['roman']['accuracy']:.2f}; negation: Hindi {ph('hi_synthetic')['negation']['accuracy']:.2f}, "
         f"Bengali {ph('bn_synthetic')['negation']['accuracy']:.2f}. "
         + (f"On the {ab[win]['hi_youtube']['n']} real sarcastic YouTube comments accuracy is "
            f"{ab[win]['hi_youtube']['accuracy']:.2f} (M4: {ab['M4']['hi_youtube']['accuracy']:.2f}). "
            if ab[win].get("hi_youtube") else "")
         + f"Sarcasm: on the {ab[win]['hi_synthetic']['n']} sarcastic synthetic rows per language, accuracy is "
         f"{ab[win]['hi_synthetic']['accuracy']:.2f} (Hindi) and "
         f"{ab[win]['bn_synthetic']['accuracy']:.2f} (Bengali), against M4 {ab['M4']['hi_synthetic']['accuracy']:.2f} / "
         f"{ab['M4']['bn_synthetic']['accuracy']:.2f}; the subsets are too small for the difference to be established. "
         f"Hindi vs Bengali: the mean test macro-F1 gap is {mean(hi_sets) - mean(bn_sets):+.3f}; the largest gap is on the "
         f"translated sets ({f3(ft['hi_translated']['macro_f1'])} vs {f3(ft['bn_translated']['macro_f1'])}), where Against "
         f"recall drops from {ft['hi_translated']['per_class']['Against']['recall']:.2f} to "
         f"{ft['bn_translated']['per_class']['Against']['recall']:.2f}.")
    if os.path.exists("outputs/final/fig_confusion_final.png"):
        doc.add_picture("outputs/final/fig_confusion_final.png", width=Cm(15.5))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption(f"Figure 2. Confusion matrices of {R['final_tag']} on the Hindi (top) and Bengali (bottom, zero-shot) tests.")

    head("8. Deployment")
    b = F["bench"]
    timing = (f"On CPU, the model ({b['model_pt_mb']:.0f} MB) labels 1,000 comments in "
              f"{b['fp32_seconds_1000_rows_' + str(b['cpu_threads']) + '_threads']:.0f} s with {b['cpu_threads']} threads and "
              f"{b['fp32_seconds_1000_rows_2_threads']:.0f} s with 2 threads; dynamic int8 is "
              + ("used" if b["use_int8"] else "not used") + f" (macro-F1 change: Hindi {-b['int8_drop']['hindi_tests']:+.3f}, "
              f"Bengali {-b['int8_drop']['bengali_tests']:+.3f}; rule: {b['rule']})."
              if b else "CPU timing: not yet measured.")
    s = load("deploy/share_test.json")
    live = (f" Through the public link, 20 single comments took {s['seconds_20_comments']:.0f} s in total and a "
            f"{s['rows']:,}-row input.csv {s['seconds_1000_rows']:.0f} s, and the returned output_25.csv "
            + ("kept every Id in order." if s["output_contract_ok"] else "did NOT keep the Ids in order.")
            if s else " End-to-end test through the public link: not yet measured.")
    para("src/predict_file.py reads input.csv (Id, text) and writes output_25.csv (Id, label) with every Id in the same "
         "order. A Gradio application offers a single-comment tab (label, three probabilities, sarcasm probability, "
         "detected script), a CSV tab with the same input/output contract, and an API (gradio_client). It runs on the "
         "laptop GPU and is published through a free Cloudflare quick tunnel (deploy/run_local.py prints the public "
         "https://*.trycloudflare.com URL; the link is live while the laptop runs it). The model weights are available "
         f"at {MODEL_LINK_TEXT}. {timing}{live}")

    head("9. Limitations and Ethics")
    para("No test set is real, independently annotated Hindi or Bengali social-media data: they are machine translations, "
         "LLM-generated comments (human-reviewed), the team pilot and one annotator's YouTube labels"
         + (f" (the held-out YouTube test has {ft['hi_youtube']['n']} comments from {F['yt_test_videos']} videos and is "
            "None-heavy, so its interval is wide)" if "hi_youtube" in ft else "") + ". The "
         "synthetic test set shares a generator with synthetic training data, so its scores are optimistic. Results use one "
         "seed. YouTube comments are public; no usernames, channel ids or profile links are stored, and the raw download is "
         "not redistributed. GWStance has no licence and NLLB-200 is non-commercial, so the work is research-only. Claude "
         "(Anthropic) was used as a coding assistant; all results come from the code in the repository.")

    head("10. Conclusion")
    para(f"Training on English and Hindi only, a sarcasm-aware network on XLM-R large reached CV macro-F1 "
         f"{f3(wcv['macro_f1_mean'])} and transferred zero-shot to Bengali with a mean test macro-F1 of {f3(mean(bn_sets))}"
         + (f" (Hindi on the same set types: {f3(mean(hi_sets))}); on real YouTube comments it reaches only "
            f"{f3(ft['hi_youtube']['macro_f1'])}, so the proxy test sets overstate real-world accuracy" if "hi_youtube" in ft else "")
         + ". Next steps: a larger real Hindi and Bengali test set with several annotators, repeated runs over several "
         "seeds, and more varied training data for sarcasm, the rare Against class and Bengali negation.")

    head("References")
    for i, ref in enumerate(REFS, 1):
        p = para(f"[{i}] {ref}", align=WD_ALIGN_PARAGRAPH.LEFT)
        p.runs[0].font.size = Pt(size - 1.5)
        p.paragraph_format.space_after = Pt(0.5)
    return doc


def main():
    F = facts()
    for size in (10.5, 10, 9.5, 9):
        build(F, size).save(OUT)
        pages = word_pages(OUT)
        print(f"body {size} pt -> {pages} pages")
        if pages is None or pages <= 6:
            break
    assert pages is None or pages <= 6, "paper is longer than 6 pages"
    print(f"wrote {OUT} (+ PDF when Word is present); pages {pages if pages else 'NOT verified (no Word)'}")


def selfcheck():
    import re
    src = open(__file__, encoding="utf-8").read()
    body = src[src.index("def build("):src.index("def main(")]
    # every decimal number in the text must come from data (no literals like 0.783 typed into the prose)
    literals = re.findall(r'"[^"\n]*\b0\.\d{2,}[^"\n]*"', body)
    assert not literals, literals
    assert len(REFS) == 12 and all(re.search(r"\(\d{4}\)", r) for r in REFS)
    print("make_paper.py self-check passed")


if __name__ == "__main__":
    selfcheck() if "--check" in sys.argv else main()
