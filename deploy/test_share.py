"""End-to-end test of the live public URL (from deploy/last_url.txt) with gradio_client:
20 comments (10 Hindi, 10 Bengali) through /classify, and a 1,000-row fake input.csv through /predict_csv, checking that
output_25.csv has every input Id in the same order. Writes deploy/share_test.json.
Run (while deploy/run_local.py is running): python deploy/test_share.py      Self-check: --check
"""
import json
import os
import sys
import tempfile
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HI = ["हर साल गर्मी बढ़ती जा रही है, अब तो डर लगता है", "ये सब पश्चिमी देशों का प्रोपेगेंडा है", "वीडियो बहुत अच्छा है भाई",
      "ग्लेशियर पिघल रहे हैं, सरकार को कुछ करना चाहिए", "दिसंबर में रज़ाई ओढ़ के ग्लोबल वार्मिंग मना रहे हैं 😂",
      "बादल फटना क्या होता है?", "पेड़ लगाओ वरना पानी नहीं बचेगा", "मौसम तो हमेशा से बदलता आया है",
      "garmi bahut badh gayi hai yaar, kuch karna padega", "global warming kuch nahi hai, sab funding ka khel hai"]
BN = ["এই গরম আর সহ্য হয় না, কিছু করতে হবে", "সব মিডিয়ার নাটক, পৃথিবী গরম হচ্ছে না", "ভিডিওটা দারুণ হয়েছে",
      "হিমবাহ গলে যাচ্ছে, আমাদের নদী শুকিয়ে যাবে", "এত ঠান্ডা, আর বলছে বিশ্ব উষ্ণায়ন! হাস্যকর",
      "ঘূর্ণিঝড় কেন এত বাড়ছে?", "গাছ কাটা বন্ধ না করলে বিপদ", "প্রকৃতি নিজের নিয়মে চলে, এতে চিন্তার কিছু নেই",
      "bonna ar cyclone dekhe bujhchi bipod asche", "sob hype, kichu hobe na"]


def fake_input(path, n=1000):
    """500 Hindi + 500 Bengali rows (recycled from the 20) with some empty/emoji/English rows; shuffled Ids."""
    import random
    rng = random.Random(42)
    texts = [HI[i % 10] for i in range(n // 2)] + [BN[i % 10] for i in range(n - n // 2)]
    for i in range(0, n, 97):
        texts[i] = rng.choice(["", "😂😂", "Climate change is real", "None", "   "])
    ids = [f"T{k:04d}" for k in rng.sample(range(n), n)]
    pd.DataFrame({"Id": ids, "text": texts}).to_csv(path, index=False, encoding="utf-8")
    return ids


def check_output(path, ids):
    out = pd.read_csv(path, dtype=str, keep_default_na=False)
    return out.columns.tolist() == ["Id", "label"] and out.Id.tolist() == ids and set(out.label) <= {"Favour", "Against", "None"}


def main(url=None):
    """url=None: the public link from last_url.txt (-> share_test.json); --url <local URL> -> local_test.json."""
    from gradio_client import Client, handle_file
    public = url is None
    url = url or [l.split(": ", 1)[1].strip() for l in open(os.path.join(HERE, "last_url.txt"), encoding="utf-8")
                  if l.startswith("public:")][0]
    assert url and url != "None", "no public URL in deploy/last_url.txt (the share link was not created)"
    c = Client(url, verbose=False)
    res = {"url": url, "comments": []}
    t0 = time.time()
    for lang, texts in (("hi", HI), ("bn", BN)):
        for t in texts:
            s = time.time()
            label, probs, sarcasm, script = c.predict(t, api_name="/classify")
            res["comments"].append({"lang": lang, "label": label, "sarcasm": sarcasm, "script": script,
                                    "seconds": round(time.time() - s, 2)})
    res["seconds_20_comments"] = round(time.time() - t0, 1)
    inp = os.path.join(tempfile.mkdtemp(), "input.csv")
    ids = fake_input(inp)
    t0 = time.time()
    out = c.predict(handle_file(inp), "Favour,Against,None", api_name="/predict_csv")
    res["seconds_1000_rows"] = round(time.time() - t0, 1)
    res["output_contract_ok"] = check_output(out, ids)
    res["rows"] = len(ids)
    out_json = os.path.join(HERE, "share_test.json" if public else "local_test.json")  # only a public run feeds the paper
    json.dump(res, open(out_json, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "comments"}, indent=1))
    assert res["output_contract_ok"], "output_25.csv does not match the input Ids/order"


def selfcheck():
    d = tempfile.mkdtemp()
    ids = fake_input(os.path.join(d, "in.csv"))
    df = pd.read_csv(os.path.join(d, "in.csv"), dtype=str, keep_default_na=False)
    assert len(ids) == 1000 and len(set(ids)) == 1000 and (df.text == "").sum() >= 1
    pd.DataFrame({"Id": ids, "label": "None"}).to_csv(os.path.join(d, "out.csv"), index=False)
    assert check_output(os.path.join(d, "out.csv"), ids)
    pd.DataFrame({"Id": ids[::-1], "label": "None"}).to_csv(os.path.join(d, "bad.csv"), index=False)
    assert not check_output(os.path.join(d, "bad.csv"), ids)  # a reordered output must fail
    print("test_share.py self-check passed")


if __name__ == "__main__":
    selfcheck() if "--check" in sys.argv else main(sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else None)
