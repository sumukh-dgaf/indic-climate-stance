"""Upload models/final/ to a public Hugging Face MODEL repo (no Space). Run only after `huggingface-cli login`:
    python deploy/upload_model.py            (repo <your-username>/indic-climate-stance-sasn-xlmr; --repo overrides)
It creates the repo (public), writes a model card, and uploads config, tokenizer, weights and run_info.json.
Self-check (no network): python deploy/upload_model.py --check
"""
import argparse
import json
import os
import sys

FILES = ["config.json", "model.pt", "run_info.json", "tokenizer.json", "tokenizer_config.json"]


def card(model_dir, repo):
    info = json.load(open(os.path.join(model_dir, "run_info.json")))
    res = json.load(open("outputs/final/results.json")) if os.path.exists("outputs/final/results.json") else {}
    tests = res.get("final_test", {})
    lines = ["---", "license: cc-by-nc-4.0", "language: [hi, bn, en]", "pipeline_tag: text-classification",
             "tags: [stance-detection, climate-change, cross-lingual, hindi, bengali]", "---", "",
             f"# {repo}", "",
             "Stance toward *Climate change and global warming is a serious concern.*: Favour / Against / None.",
             f"Architecture: {info['kind']} (sarcasm-aware stance network) on encoder `{info.get('encoder')}`; trained on "
             "English + Hindi only, so Bengali is zero-shot. Code, data statement and paper: "
             "https://github.com/sumukh-dgaf/indic-climate-stance", "",
             "Test macro-F1 (bootstrap 95% CI): " + "; ".join(f"{n} {v['macro_f1']:.3f} [{v['ci95'][0]:.2f}-{v['ci95'][1]:.2f}]"
                                                                for n, v in tests.items()), "",
             "Load: rebuild with `src/sasn.py` (`predict_file.load_final(<folder>)`) from this config and `model.pt`.", "",
             "Licence: research and non-commercial use only (CC-BY-NC-4.0): the training data includes NLLB-200 "
             "translations (CC-BY-NC-4.0) and GWStance text, which has no licence. Test sets are proxies (machine-translated, "
             "LLM-generated, team pilot, one annotator's YouTube labels); do not use it to make decisions about people."]
    return "\n".join(lines) + "\n"


REPO_NAME = "indic-climate-stance-sasn-xlmr"
FINAL_TAG = "M5-xlmrL_D"  # upload only the final model: SASN on XLM-R large, trained on pool D (Colab)


def main(repo, model_dir="models/final"):
    from huggingface_hub import HfApi, whoami
    missing = [f for f in FILES if not os.path.exists(os.path.join(model_dir, f))]
    assert not missing, f"missing in {model_dir}: {missing}"
    tag = json.load(open("outputs/final/results.json")).get("final_tag")
    assert tag == FINAL_TAG, f"models/final is {tag}, not {FINAL_TAG}: put the Colab model in place and run the report first"
    repo = repo or REPO_NAME
    if "/" not in repo:
        repo = f"{whoami()['name']}/{repo}"  # the account of `huggingface-cli login`; the token itself is never printed
    api = HfApi()
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    open(os.path.join(model_dir, "README.md"), "w", encoding="utf-8").write(card(model_dir, repo))
    api.upload_folder(repo_id=repo, folder_path=model_dir, repo_type="model", allow_patterns=FILES + ["README.md"])
    url = f"https://huggingface.co/{repo}"
    json.dump({"repo": repo, "url": url}, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_model.json"), "w"))
    print(f"uploaded {model_dir} to {url}")


def selfcheck():
    import tempfile
    d = tempfile.mkdtemp()
    json.dump({"kind": "M5", "encoder": "xlm-roberta-large", "labels": ["Favour", "Against", "None"]},
              open(os.path.join(d, "run_info.json"), "w"))
    c = card(d, "user/repo")
    assert c.startswith("---\nlicense: cc-by-nc-4.0") and "zero-shot" in c and "user/repo" in c
    print("upload_model.py self-check passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    selfcheck() if a.check else main(a.repo)
