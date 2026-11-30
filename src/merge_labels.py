"""Merge Sumukh's labels from data/youtube/labelling/label_sumukh.xlsx into the final Hindi YouTube dataset.

1. validate every labelled row of the label and reserve sheets (allowed values, stance AND sarcastic filled, row_ids
   untouched); print each problem with sheet and Excel row number and stop if there is any
2. self-consistency on the 25 hidden repeats: stance agreement and Cohen's kappa (the FIRST copy's label is kept)
3. drop Discard, add labelled reserve rows, warn if fewer than 500 usable comments
4. write data/youtube/youtube_hindi_stance.csv and outputs/youtube_dataset_stats.md/.json
Labels are human, single annotator (Sumukh Gupta). Run: python src/merge_labels.py    Self-check: --check
"""
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_labelling_sample import BOOK, CAP, KEY, N_RESERVE, POOL, SARCASM, SEED, STANCES, read_sheet  # noqa: E402

FINAL, OUT, TARGET = "data/youtube/youtube_hindi_stance.csv", "outputs/youtube_dataset_stats", 500
SOURCE = "human (single annotator)"
CANON_STANCE = {s.lower(): s for s in STANCES}


def load(book, key):
    sheets = {s: read_sheet(book, s) for s in ("label", "reserve")}
    for df in sheets.values():  # accept typed case variants; the drop-downs give the exact spelling
        df["stance"] = df.stance.map(lambda v: CANON_STANCE.get(v.lower(), v))
        df["sarcastic"] = df.sarcastic.str.lower()
    return sheets


def problems(sheets, key):
    out = []
    for name, df in sheets.items():
        expected = key[key.sheet == name].row_id.tolist()
        if df.row_id.tolist() != expected:
            out.append(f"{name}: row_id column was changed, sorted or has rows added/removed (restore it)")
            continue
        for r in df.itertuples():
            if r.stance == "" and r.sarcastic == "":
                continue  # not labelled
            where = f"{name} row {r.excel_row} ({r.row_id})"
            if r.stance not in STANCES:
                out.append(f"{where}: stance '{r.stance}' is not one of {STANCES}" if r.stance else f"{where}: stance is empty")
            if r.sarcastic not in SARCASM:
                out.append(f"{where}: sarcastic '{r.sarcastic}' is not yes/no" if r.sarcastic else f"{where}: sarcastic is empty")
    return out


def consistency(label, key):
    from sklearn.metrics import cohen_kappa_score
    lab = label.set_index("row_id")
    rep = key[key.is_repeat == "yes"]
    pairs = [(lab.loc[f], lab.loc[r]) for f, r in zip(rep.first_row_id, rep.row_id)
             if lab.loc[f, "stance"] != "" and lab.loc[r, "stance"] != ""]
    if not pairs:
        return {"pairs_labelled": 0, "stance_agreement": None, "stance_kappa": None, "sarcastic_agreement": None}
    a, b = [p[0].stance for p in pairs], [p[1].stance for p in pairs]
    k = cohen_kappa_score(a, b, labels=STANCES)
    return {"pairs_labelled": len(pairs), "of_repeats": len(rep),
            "stance_agreement": round(sum(x == y for x, y in zip(a, b)) / len(pairs), 4),
            "stance_kappa": None if pd.isna(k) else round(float(k), 4),  # undefined when one label is used throughout
            "sarcastic_agreement": round(sum(p[0].sarcastic == p[1].sarcastic for p in pairs) / len(pairs), 4)}


def build(sheets, key, pool):
    k = key.set_index("row_id")
    first = sheets["label"][sheets["label"].row_id.map(k.is_repeat) == "no"]  # repeats never enter the dataset
    rows = pd.concat([first.assign(part="label"), sheets["reserve"].assign(part="reserve")])
    done = rows[rows.stance != ""]
    usable = done[done.stance != "Discard"].copy()
    usable["id"] = usable.row_id.map(k.pool_id)
    p = pool.set_index("id")
    final = pd.DataFrame({"id": usable.id.values, "comment_id": p.loc[usable.id, "comment_id"].values,
                          "video_id": p.loc[usable.id, "video_id"].values, "text": p.loc[usable.id, "text"].values,
                          "stance": usable.stance.values, "sarcastic": usable.sarcastic.values,
                          "script": p.loc[usable.id, "script"].values, "has_emoji": p.loc[usable.id, "has_emoji"].values,
                          "label_source": SOURCE})
    counts = {"label_rows_labelled": int((done.part == "label").sum()), "label_rows_unlabelled": int(((rows.part == "label") & (rows.stance == "")).sum()),
              "reserve_rows_labelled": int((done.part == "reserve").sum()),
              "discard": {"label": int(((done.part == "label") & (done.stance == "Discard")).sum()),
                          "reserve": int(((done.part == "reserve") & (done.stance == "Discard")).sum())}}
    counts["discard"]["total"] = counts["discard"]["label"] + counts["discard"]["reserve"]
    return final, counts


def stats(final, counts, cons):
    per_video = final.video_id.value_counts()
    return {"labels": "human, single annotator (Sumukh Gupta); guide docs/LABELLING_GUIDE_YOUTUBE.md",
            "total": len(final), "target": TARGET,
            "per_class": final.stance.value_counts().reindex(STANCES[:3], fill_value=0).astype(int).to_dict(),
            "sarcasm_rate": round(float((final.sarcastic == "yes").mean()), 4) if len(final) else None,
            "script_split": final.script.value_counts().to_dict(),
            "emoji_rate": round(float((final.has_emoji == "yes").mean()), 4) if len(final) else None,
            "comments_per_video": {"videos": int(per_video.size), "min": int(per_video.min()) if len(final) else 0,
                                   "median": float(per_video.median()) if len(final) else 0,
                                   "max": int(per_video.max()) if len(final) else 0, "by_video": per_video.astype(int).to_dict()},
            **counts, "self_consistency": cons,
            "sample_design": {"main": 500, "reserve": N_RESERVE, "hidden_repeats": 25, "max_per_video": CAP, "seed": SEED}}


def write_md(s, path):
    c = s["self_consistency"]
    f = lambda v: "not measured" if v is None else f"{v:.3f}"  # noqa: E731
    L = ["# Hindi YouTube stance dataset (generated by src/merge_labels.py)", "", f"Labels: {s['labels']}.", "",
         f"Usable comments: **{s['total']}** (target {s['target']}): " + ", ".join(f"{k} {v}" for k, v in s["per_class"].items()) + ".",
         f"Sarcasm rate {f(s['sarcasm_rate'])}; emoji rate {f(s['emoji_rate'])}; script split "
         + ", ".join(f"{k} {v}" for k, v in s["script_split"].items()) + ".",
         f"Comments per video: {s['comments_per_video']['videos']} videos, min {s['comments_per_video']['min']}, "
         f"median {s['comments_per_video']['median']:g}, max {s['comments_per_video']['max']}.",
         f"Discarded: {s['discard']['total']} (label sheet {s['discard']['label']}, reserve {s['discard']['reserve']}). "
         f"Label rows left unlabelled: {s['label_rows_unlabelled']}; reserve rows labelled: {s['reserve_rows_labelled']}.", "",
         f"Self-consistency on hidden repeats ({c['pairs_labelled']} pairs labelled): stance agreement "
         f"{f(c['stance_agreement'])}, Cohen's kappa {f(c['stance_kappa'])}, sarcastic agreement {f(c['sarcastic_agreement'])}.", ""]
    open(path, "w", encoding="utf-8").write("\n".join(L))


def main():
    key = pd.read_csv(KEY, dtype=str, keep_default_na=False)
    pool = pd.read_csv(POOL, dtype=str, keep_default_na=False)
    sheets = load(BOOK, key)
    errs = problems(sheets, key)
    if errs:
        print("\n".join(errs))
        sys.exit(f"{len(errs)} problem(s) in {BOOK}: fix them and run again (nothing was written)")
    cons = consistency(sheets["label"], key)
    final, counts = build(sheets, key, pool)
    if len(final) < TARGET:
        print(f"WARNING: only {len(final)} usable comments (target {TARGET}): label more rows or reserve rows")
    s = stats(final, counts, cons)
    final.to_csv(FINAL, index=False)
    json.dump(s, open(OUT + ".json", "w", encoding="utf-8"), indent=1)
    write_md(s, OUT + ".md")
    print(json.dumps({k: s[k] for k in ("total", "per_class", "sarcasm_rate", "discard", "self_consistency")}, indent=1))
    print(f"wrote {FINAL} and {OUT}.md/.json")


def selfcheck():
    import tempfile
    from openpyxl import load_workbook
    from make_labelling_sample import write_book
    pool = pd.DataFrame({"id": [f"yt_{i}" for i in range(6)], "comment_id": [f"c{i}" for i in range(6)],
                         "video_id": ["v1", "v1", "v2", "v2", "v3", "v3"], "text": [f"t{i}" for i in range(6)],
                         "script": ["romanised", "devanagari"] * 3, "has_emoji": ["no", "yes"] * 3})
    key = pd.DataFrame([("r001", "yt_0", "label", "no", ""), ("r002", "yt_1", "label", "no", ""),
                        ("r003", "yt_2", "label", "no", ""), ("r004", "yt_0", "label", "yes", "r001"),
                        ("r005", "yt_3", "label", "no", ""), ("s01", "yt_4", "reserve", "no", ""),
                        ("s02", "yt_5", "reserve", "no", "")],
                       columns=["row_id", "pool_id", "sheet", "is_repeat", "first_row_id"])
    path = os.path.join(tempfile.mkdtemp(), "fake.xlsx")
    write_book([(r, "x") for r in key.row_id[:5]], [("s01", "x"), ("s02", "x")], path, "rules")
    wb = load_workbook(path)
    for ws, vals in ((wb["label"], [("Favour", "no"), ("discard", "no"), ("Against", "yes"), ("None", "no"), ("None", "no")]),
                     (wb["reserve"], [("Favour", "yes"), (None, None)])):
        for i, (st, sa) in enumerate(vals, start=2):
            ws.cell(i, 3, st)
            ws.cell(i, 4, sa)
    wb.save(path)
    sheets = load(path, key)
    assert problems(sheets, key) == []
    cons = consistency(sheets["label"], key)
    assert cons["pairs_labelled"] == 1 and cons["stance_agreement"] == 0.0  # r001 Favour vs repeat r004 None
    final, counts = build(sheets, key, pool)
    assert final.id.tolist() == ["yt_0", "yt_2", "yt_3", "yt_4"]  # yt_1 discarded, repeat dropped, s02 unlabelled
    assert final.set_index("id").stance["yt_0"] == "Favour"  # the first copy's label is kept
    assert counts["discard"] == {"label": 1, "reserve": 0, "total": 1} and counts["label_rows_unlabelled"] == 0
    assert set(final.label_source) == {SOURCE} and final.columns.tolist()[:3] == ["id", "comment_id", "video_id"]
    s = stats(final, counts, cons)
    assert s["per_class"] == {"Favour": 2, "Against": 1, "None": 1} and s["sarcasm_rate"] == 0.5
    wb = load_workbook(path)
    wb["label"].cell(3, 3, "Maybe")
    wb["label"].cell(4, 4).value = None  # cell(r, c, None) would leave the value unchanged
    wb.save(path)
    errs = problems(load(path, key), key)
    assert len(errs) == 2 and "label row 3 (r002)" in errs[0] and "label row 4 (r003): sarcastic is empty" in errs[1], errs
    print("merge_labels.py self-check passed")


if __name__ == "__main__":
    selfcheck()
    if "--check" not in sys.argv:
        main()
