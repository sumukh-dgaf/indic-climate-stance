"""Labelling sample + workbook for human labelling of the Hindi YouTube pool.

From data/youtube/hindi_pool.csv (seed 42): 500 comments to label and 50 reserve comments, with the script mix of the
pool (largest-remainder quotas) and at most 20 per video counting main + reserve together, so replacing Discard rows
with reserve rows can never push a video past 20. 25 of the 500 appear a second time under another row_id, at least
MIN_GAP rows from the first copy, to measure labelling consistency.
Writes data/youtube/labelling/label_sumukh.xlsx (READ FIRST / label / reserve) and sample_key.csv (row_id -> comment,
which rows are repeats). The workbook shows only row_id and text. Do not open sample_key.csv before labelling.
Run: python src/make_labelling_sample.py      Self-check: python src/make_labelling_sample.py --check
"""
import math
import os
import random
import sys
from collections import Counter

import pandas as pd

POOL, DIR = "data/youtube/hindi_pool.csv", "data/youtube/labelling/"
BOOK, KEY, GUIDE = DIR + "label_sumukh.xlsx", DIR + "sample_key.csv", "docs/LABELLING_GUIDE_YOUTUBE.md"
N_MAIN, N_RESERVE, N_REPEAT, CAP, SEED, MIN_GAP = 500, 50, 25, 20, 42, 50
STANCES, SARCASM = ["Favour", "Against", "None", "Discard"], ["yes", "no"]


def quotas(counts, n):
    """Largest-remainder allocation of n over the categories in proportion to counts."""
    total = sum(counts.values())
    raw = {k: n * v / total for k, v in counts.items()}
    q = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - q[k], reverse=True)[: n - sum(q.values())]:
        q[k] += 1
    return q


def sample(pool, n_main=N_MAIN, n_res=N_RESERVE, cap=CAP, seed=SEED):
    counts = pool.script.value_counts().to_dict()
    need = {"main": quotas(counts, n_main), "reserve": quotas(counts, n_res)}
    per_video, picked = Counter(), {"main": [], "reserve": []}
    for r in pool.sample(frac=1, random_state=seed).itertuples():
        if per_video[r.video_id] >= cap:
            continue
        for part in ("main", "reserve"):  # fill the main sample first, then the reserve
            if need[part][r.script] > 0:
                need[part][r.script] -= 1
                picked[part].append(r.id)
                per_video[r.video_id] += 1
                break
    assert not any(v for q in need.values() for v in q.values()), f"pool too small for the quotas: {need}"
    return picked["main"], picked["reserve"]


def layout(main_ids, n_repeat=N_REPEAT, seed=SEED, min_gap=MIN_GAP):
    """Shuffled label-sheet order with n_repeat hidden repeats. Returns key rows (first copy = the one labelled)."""
    rng = random.Random(seed)
    reps = rng.sample(main_ids, n_repeat)
    for _ in range(10000):
        order = main_ids + reps
        rng.shuffle(order)
        pos = {}
        for k, pid in enumerate(order):
            pos.setdefault(pid, []).append(k)
        if all(p[1] - p[0] >= min_gap for p in pos.values() if len(p) == 2):
            break
    else:
        raise RuntimeError("could not place the repeats far enough apart")
    key, first = [], {}
    for k, pid in enumerate(order):
        rid = f"r{k + 1:03d}"
        key.append({"row_id": rid, "pool_id": pid, "sheet": "label", "is_repeat": "yes" if pid in first else "no",
                    "first_row_id": first.get(pid, "")})
        first.setdefault(pid, rid)
    return key


def write_book(label_rows, reserve_rows, path, guide_text):
    """label_rows / reserve_rows: lists of (row_id, text). Only row_id and text are shown."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    if os.path.exists(path) and any(read_sheet(path, s).stance.ne("").any() for s in ("label", "reserve")):
        sys.exit(f"{path} already contains labels: not overwritten")
    wb = Workbook()
    guide = wb.active
    guide.title = "READ FIRST"
    guide.column_dimensions["A"].width = 150
    for line in guide_text.split("\n"):
        guide.append([line])
    for row in guide.iter_rows():
        row[0].font, row[0].alignment = Font(name="Nirmala UI", size=12), Alignment(wrap_text=True, vertical="top")
    for name, rows in (("label", label_rows), ("reserve", reserve_rows)):
        ws = wb.create_sheet(name)
        ws.append(["row_id", "text", "stance", "sarcastic"])
        for rid, text in rows:
            ws.append([rid, text, None, None])
        for col, w in zip("ABCD", (9, 95, 13, 12)):
            ws.column_dimensions[col].width = w
        for cell in ws[1]:
            cell.font, cell.fill = Font(bold=True, size=13, color="FFFFFF"), PatternFill("solid", fgColor="1F2A44")
        for i, row in enumerate(ws.iter_rows(min_row=2), start=2):
            for cell in row:
                cell.font = Font(name="Nirmala UI", size=13)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            # shortcut: estimated height (~75 characters per line at 13 pt); Excel does not auto-fit rows written by openpyxl
            ws.row_dimensions[i].height = 22 * max(1, math.ceil(len(str(row[1].value)) / 75))
        ws.freeze_panes = "A2"
        last = len(rows) + 1
        for col, values in (("C", STANCES), ("D", SARCASM)):
            dv = DataValidation(type="list", formula1='"' + ",".join(values) + '"', allow_blank=True, showErrorMessage=True,
                                errorTitle="Not allowed", error="Pick a value from the drop-down list.")
            ws.add_data_validation(dv)
            dv.add(f"{col}2:{col}{last}")
    wb.active = 1
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    wb.save(path)


def read_sheet(path, sheet):
    # keep_default_na=False: read_excel, like read_csv, would turn the label "None" into NaN and lose a class
    df = pd.read_excel(path, sheet_name=sheet, dtype=str, keep_default_na=False).fillna("")
    for c in ("stance", "sarcastic"):
        df[c] = df[c].str.strip()
    df["excel_row"] = range(2, len(df) + 2)
    return df


def main():
    pool = pd.read_csv(POOL, dtype=str, keep_default_na=False)
    main_ids, reserve_ids = sample(pool)
    key = layout(main_ids) + [{"row_id": f"s{k + 1:02d}", "pool_id": pid, "sheet": "reserve", "is_repeat": "no",
                               "first_row_id": ""} for k, pid in enumerate(reserve_ids)]
    key = pd.DataFrame(key)
    text = dict(zip(pool.id, pool.text))
    rows = lambda sheet: [(r, text[p]) for r, p in zip(key[key.sheet == sheet].row_id, key[key.sheet == sheet].pool_id)]  # noqa: E731
    write_book(rows("label"), rows("reserve"), BOOK, open(GUIDE, encoding="utf-8").read())
    key.to_csv(KEY, index=False)
    s = pool.set_index("id")
    for part, ids in (("main", main_ids), ("reserve", reserve_ids)):
        print(f"{part}: {len(ids)} comments, script {s.loc[ids].script.value_counts().to_dict()}, "
              f"max per video {s.loc[ids].video_id.value_counts().max()}")
    print(f"pool script mix: {pool.script.value_counts(normalize=True).round(3).to_dict()}")
    print(f"label sheet: {(key.sheet == 'label').sum()} rows ({(key.is_repeat == 'yes').sum()} hidden repeats); "
          f"reserve: {(key.sheet == 'reserve').sum()}; max per video main+reserve "
          f"{s.loc[main_ids + reserve_ids].video_id.value_counts().max()}")
    print(f"wrote {BOOK} and {KEY}")


def selfcheck():
    import tempfile
    assert quotas({"a": 868, "b": 904, "c": 92}, 500) == {"a": 233, "b": 242, "c": 25}  # 232.8 / 242.5 / 24.7
    pool = pd.DataFrame({"id": [f"yt_{i:04d}" for i in range(400)], "video_id": [f"v{i % 12}" for i in range(400)],
                         "script": ["devanagari"] * 180 + ["romanised"] * 190 + ["mixed"] * 30, "text": [f"t{i}" for i in range(400)]})
    main_ids, res = sample(pool, n_main=120, n_res=20, cap=12)
    both = pool.set_index("id").loc[main_ids + res]
    assert len(main_ids) == 120 and len(res) == 20 and not set(main_ids) & set(res)
    assert both.video_id.value_counts().max() <= 12  # cap holds over main + reserve
    assert pool.set_index("id").loc[main_ids].script.value_counts().to_dict() == quotas(pool.script.value_counts().to_dict(), 120)
    key = pd.DataFrame(layout(main_ids, n_repeat=10, min_gap=10))
    assert len(key) == 130 and key.row_id.is_unique and (key.is_repeat == "yes").sum() == 10
    rep = key[key.is_repeat == "yes"]
    assert (rep.pool_id.map(dict(zip(key[key.is_repeat == "no"].pool_id, key[key.is_repeat == "no"].row_id))) == rep.first_row_id).all()
    path = os.path.join(tempfile.mkdtemp(), "b.xlsx")
    write_book([("r001", "garmi bahut hai"), ("r002", "ये सब हाइप है")], [("s01", "x y z")], path, "rules")
    from openpyxl import load_workbook
    wb = load_workbook(path)
    assert wb.sheetnames == ["READ FIRST", "label", "reserve"]
    ws = wb["label"]
    assert [c.value for c in ws[1]] == ["row_id", "text", "stance", "sarcastic"]  # nothing that hints at a label
    assert ws.freeze_panes == "A2" and len(ws.data_validations.dataValidation) == 2
    assert read_sheet(path, "label").stance.eq("").all()
    print("make_labelling_sample.py self-check passed")


if __name__ == "__main__":
    selfcheck()
    if "--check" not in sys.argv:
        main()
