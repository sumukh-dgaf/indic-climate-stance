"""YouTube comments -> Hindi pool (official YouTube Data API v3).

1. key     : YOUTUBE_API_KEY from .env; if missing, asked with a hidden prompt, tested with one cheap call, appended to .env
2. download: commentThreads.list (top-level, plainText, relevance, up to 150 per video) -> data/youtube/raw_comments.csv
             kept fields: comment_id, video_id, text, like_count, published_at (no author names, channel ids or URLs)
3. filter  : Devanagari (>= 30% of letters) or Romanised Hindi (>= 2 common Hindi words); drop link-only, emoji-only,
             < 3 words, English-only, exact and near duplicates -> data/youtube/hindi_pool.csv + collection_stats.json/.md
Run:          python src/scrape_youtube.py                 (you type the key yourself when asked; it is never printed)
Filter only:  python src/scrape_youtube.py --filter-only   (step 3 again from raw_comments.csv, no network)
Self-check:   python src/scrape_youtube.py --check         (no network)
"""
import getpass
import json
import os
import re
import subprocess
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_synthetic import near_dup_mask, norm  # noqa: E402  (char TF-IDF cosine > 0.85, same as the synthetic data)

API = "https://www.googleapis.com/youtube/v3/"
DIR = "data/youtube/"
IDS, RAW, POOL = DIR + "video_ids.txt", DIR + "raw_comments.csv", DIR + "hindi_pool.csv"
STATS = DIR + "collection_stats"
MAX_PER_VIDEO = 150
HINDI_WORDS = {"hai", "nahi", "kya", "toh", "bhi", "ho", "ki", "ka", "ke", "mein", "bhai", "yaar", "sab", "kuch", "garmi",
               "mausam", "log", "hum", "aap"}
URL = re.compile(r"https?://\S+|www\.\S+")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿]")


# ---------------- 1. key
def get_key():
    from dotenv import load_dotenv
    load_dotenv()
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if key:
        return key
    if subprocess.run(["git", "check-ignore", "-q", ".env"]).returncode != 0:
        sys.exit(".env is not git-ignored: add it to .gitignore before storing a key")
    key = getpass.getpass("YouTube API key (input hidden): ").strip()
    first = open(IDS).read().split()[0]
    r = api("videos", {"part": "id", "id": first}, key)  # 1 quota unit
    if r.status_code != 200:
        sys.exit(f"key test failed: HTTP {r.status_code} {reason(r)}; nothing was saved")
    with open(".env", "a+", encoding="utf-8") as f:
        f.seek(0)
        if f.read()[-1:] not in ("", "\n"):
            f.write("\n")
        f.write(f"YOUTUBE_API_KEY={key}\n")
    print("key works; appended to .env (git-ignored)")
    return key


def api(endpoint, params, key):
    import requests
    # key in a header, not the URL, so it never appears in an error message or log
    return requests.get(API + endpoint, params=params, headers={"x-goog-api-key": key}, timeout=30)


def reason(r):
    try:
        return r.json()["error"]["errors"][0]["reason"]
    except (ValueError, KeyError, IndexError):
        return r.text[:120]


# ---------------- 2. download
def parse_items(j, video_id):
    rows = []
    for it in j.get("items", []):
        top = it["snippet"]["topLevelComment"]
        s = top["snippet"]
        rows.append({"comment_id": top["id"], "video_id": video_id, "text": s.get("textDisplay", ""),
                     "like_count": int(s.get("likeCount", 0)), "published_at": s.get("publishedAt", "")})
    return rows


def fetch_video(video_id, key):
    rows, token = [], None
    while len(rows) < MAX_PER_VIDEO:
        p = {"part": "snippet", "videoId": video_id, "maxResults": 100, "textFormat": "plainText", "order": "relevance"}
        if token:
            p["pageToken"] = token
        r = api("commentThreads", p, key)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code} {reason(r)}")
        j = r.json()
        rows += parse_items(j, video_id)
        token = j.get("nextPageToken")
        if not token:
            break
    return rows[:MAX_PER_VIDEO]


def download(key):
    ids = [v.strip() for v in open(IDS) if v.strip()]
    rows, errors = [], {}
    for k, vid in enumerate(ids, 1):
        try:
            got = fetch_video(vid, key)
            rows += got
            print(f"{k:2d}/{len(ids)} {vid}: {len(got)} comments")
        except Exception as e:  # comments disabled, private or deleted video: log and continue
            errors[vid] = str(e)[:200]
            print(f"{k:2d}/{len(ids)} {vid}: ERROR {errors[vid]}")
    df = pd.DataFrame(rows, columns=["comment_id", "video_id", "text", "like_count", "published_at"])
    df.to_csv(RAW, index=False)
    json.dump(errors, open(DIR + "download_errors.json", "w"), indent=1)
    print(f"wrote {RAW}: {len(df)} comments from {df.video_id.nunique()} videos; {len(errors)} videos failed")
    return df, errors


# ---------------- 3. filter
def letters(text):
    """(Devanagari letters, all letters); vowel signs count as letters, digits/emoji/punctuation do not."""
    ls = [c for c in text if unicodedata.category(c)[0] in "LM"]
    return sum(0x0900 <= ord(c) <= 0x097F for c in ls), len(ls)


def script_of(text):
    """devanagari / mixed / romanised, or None if the comment is not Hindi by the agreed rules."""
    dev, total = letters(text)
    if total and dev / total >= 0.30:
        return "devanagari" if dev / total >= 0.80 else "mixed"
    words = set(re.findall(r"[a-z]+", text.lower()))
    return "romanised" if len(words & HINDI_WORDS) >= 2 else None


def filter_pool(raw):
    """Returns (pool, removed-per-filter counts). Filters run in this order; each count is what that step removed."""
    df = raw.copy()
    df["text"] = df.text.fillna("").astype(str).str.strip()
    df["no_url"] = df.text.map(lambda t: URL.sub(" ", t).strip())
    removed = {}

    def drop(name, keep):
        nonlocal df
        removed[name] = int((~keep).sum())
        df = df[keep]

    drop("link_only_or_empty", df.no_url.map(lambda t: any(c.isalnum() or EMOJI.match(c) for c in t)))
    drop("emoji_only", df.no_url.map(lambda t: letters(t)[1] > 0))
    drop("under_3_words", df.no_url.map(lambda t: len(t.split()) >= 3))
    df = df.assign(script=df.text.map(script_of))
    drop("not_hindi", df.script.notna())
    drop("exact_duplicate", ~df.text.map(norm).duplicated())
    drop("near_duplicate", pd.Series(near_dup_mask(df.text.tolist()), index=df.index) if len(df) else df.text.eq(""))
    df = df.assign(has_emoji=df.text.map(lambda t: "yes" if EMOJI.search(t) else "no")).reset_index(drop=True)
    df.insert(0, "id", [f"yt_{i:05d}" for i in range(len(df))])
    return df[["id", "comment_id", "video_id", "text", "like_count", "published_at", "script", "has_emoji"]], removed


def write_stats(raw, pool, removed, errors):
    per_video = pd.DataFrame({"downloaded": raw.groupby("video_id").size(), "kept": pool.groupby("video_id").size()})
    per_video = per_video.reindex([v.strip() for v in open(IDS) if v.strip()]).fillna(0).astype(int)
    s = {"videos_listed": len(per_video), "videos_with_comments": int((per_video.downloaded > 0).sum()),
         "videos_failed": errors, "downloaded": len(raw), "kept": len(pool), "removed_by_filter": removed,
         "script_split": pool.script.value_counts().to_dict(), "has_emoji": pool.has_emoji.value_counts().to_dict(),
         "per_video": per_video.to_dict(orient="index")}
    json.dump(s, open(STATS + ".json", "w"), indent=1)
    L = ["# YouTube collection statistics (generated by src/scrape_youtube.py)", "",
         f"Videos listed: {s['videos_listed']}; with comments downloaded: {s['videos_with_comments']}; failed: {len(errors)}.",
         f"Comments downloaded: {len(raw)}; kept in the Hindi pool: {len(pool)}.", "", "| Filter (in order) | Removed |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in removed.items()]
    L += ["", "Script split: " + ", ".join(f"{k} {v}" for k, v in s["script_split"].items()),
          "Has emoji: " + ", ".join(f"{k} {v}" for k, v in s["has_emoji"].items()), "",
          "| Video | Downloaded | Kept |", "|---|---|---|"] + [f"| {v} | {r.downloaded} | {r.kept} |" for v, r in per_video.iterrows()]
    if errors:
        L += ["", "Failed videos: " + "; ".join(f"{v}: {e}" for v, e in errors.items())]
    open(STATS + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    if "--filter-only" in sys.argv:
        raw = pd.read_csv(RAW, dtype={"text": str}, keep_default_na=False)
        errors = json.load(open(DIR + "download_errors.json")) if os.path.exists(DIR + "download_errors.json") else {}
    else:
        raw, errors = download(get_key())
    pool, removed = filter_pool(raw)
    pool.to_csv(POOL, index=False)
    write_stats(raw, pool, removed, errors)
    print(f"Hindi pool: {len(pool)} of {len(raw)} comments -> {POOL}; removed {removed}")
    print(f"script split {pool.script.value_counts().to_dict()}; stats in {STATS}.json/.md")


def selfcheck():
    assert script_of("ये गर्मी हर साल बढ़ रही है") == "devanagari"
    assert script_of("ये climate change बहुत खतरनाक है भाई") == "mixed"  # 17 of 30 letters Devanagari
    assert script_of("climate change बहुत serious issue है भाई") is None  # 9 of 34 (< 30%), no Romanised Hindi words
    assert script_of("bhai garmi bahut hai yaar") == "romanised"
    assert script_of("Global warming is a hoax, wake up people") is None  # English only
    assert script_of("hai so good video") is None  # only one Hindi word
    j = {"items": [{"snippet": {"topLevelComment": {"id": "c1", "snippet": {
        "textDisplay": "bhai garmi hai", "likeCount": 3, "publishedAt": "2026-01-01T00:00:00Z", "authorDisplayName": "X"}}}}]}
    r = parse_items(j, "vid")
    assert r == [{"comment_id": "c1", "video_id": "vid", "text": "bhai garmi hai", "like_count": 3,
                  "published_at": "2026-01-01T00:00:00Z"}]  # author name is NOT kept
    raw = pd.DataFrame({"comment_id": [f"c{i}" for i in range(9)], "video_id": "v", "like_count": 0, "published_at": "",
                        "text": ["https://t.co/x", "😂😂😂", "garmi hai", "This is English only text",
                                 "yaar garmi bahut hai aaj", "Yaar garmi bahut hai aaj", "यह गर्मी बहुत ज़्यादा है 🔥",
                                 "यह गर्मी बहुत ज़्यादा है!! 🔥", "sab log kuch karo warna mausam bigdega"]})
    pool, rm = filter_pool(raw)
    assert rm == {"link_only_or_empty": 1, "emoji_only": 1, "under_3_words": 1, "not_hindi": 1, "exact_duplicate": 1,
                  "near_duplicate": 1}, rm
    assert len(pool) == 3 and set(pool.script) == {"romanised", "devanagari"} and pool.id.iloc[0] == "yt_00000"
    assert pool.set_index("comment_id").loc["c6", "has_emoji"] == "yes"
    print("scrape_youtube.py self-check passed (no network)")


if __name__ == "__main__":
    selfcheck()
    if "--check" not in sys.argv:
        main()
