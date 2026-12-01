"""Pack the final Colab run into colab_bundle.zip (git-ignored: it holds GWStance-derived English and translated text).

The run trains M5-xlmrL on training pool D and predicts every fixed test set, so the bundle holds the code, the
requirements, and exactly the data files src/data.py reads for pool D and the test sets. Never .env, models/ or raw
YouTube downloads.
Run: python src/make_colab_bundle.py      then upload colab_bundle.zip to Google Drive folder MyDrive/indic_stance/
Self-check: python src/make_colab_bundle.py --check
"""
import glob
import os
import sys
import zipfile

OUT = "colab_bundle.zip"
REQUIRED = ["src/*.py", "requirements.txt", "requirements-colab.txt",
            "data/splits/english_train.csv", "data/splits/english_val.csv", "data/splits/english_test.csv",  # EN + en_test
            "data/translated/hi_train.csv", "data/translated/hi_val.csv",                                   # HI-TR
            "data/translated/hi_test.csv", "data/translated/bn_test.csv",                                    # translated tests
            "data/synthetic/indic_synthetic_v1.csv", "data/synthetic/generation_stats.json",                # HI-SYN + tests
            "data/pilot_indic_stance.csv", "data/youtube/youtube_hindi_stance.csv"]                         # pilot, HI-YT + test
FORBIDDEN = (".env", "models/", "raw_comments.csv", "download_errors.json")


def files():
    found, missing = [], []
    for pattern in REQUIRED:
        hits = sorted(glob.glob(pattern))
        (found.extend(hits) if hits else missing.append(pattern))
    return [f.replace(os.sep, "/") for f in found], missing


def build(out=OUT):
    found, missing = files()
    if missing:
        sys.exit(f"missing {missing}: build them first (make_splits.py, translate.py, merge_labels.py)")
    bad = [f for f in found if any(x in f for x in FORBIDDEN)]
    assert not bad, f"refusing to bundle {bad}"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in found:
            z.write(f, f)
    return zipfile.ZipFile(out).namelist()


def main():
    names = build()
    print(f"wrote {OUT}: {len(names)} files, {os.path.getsize(OUT) / 1e6:.1f} MB")
    for n in names:
        if not n.startswith("src/"):
            print("  ", n)


def selfcheck():
    import tempfile
    _, missing = files()
    if missing:  # fresh clone: the git-ignored data is absent, so only the file list itself is checked
        assert all(any(m == r for r in REQUIRED) for m in missing)
        print(f"make_colab_bundle.py self-check passed (data not present here: {len(missing)} files, bundle not built)")
        return
    names = build(os.path.join(tempfile.mkdtemp(), "b.zip"))
    assert "src/experiments.py" in names and "data/youtube/youtube_hindi_stance.csv" in names
    assert not [n for n in names if any(x in n for x in FORBIDDEN)]
    print("make_colab_bundle.py self-check passed")


if __name__ == "__main__":
    selfcheck() if "--check" in sys.argv else main()
