"""Assemble the Hugging Face Space folder: copy the src/ modules the app imports into deploy/space/src/ (git-ignored).

Run: python deploy/build_space.py        Self-check: python deploy/build_space.py --check
Nothing is uploaded here; uploading needs `huggingface-cli login` by the owner (see docs/HANDOFF.md).
"""
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPACE = os.path.join(ROOT, "deploy", "space")
# everything predict_file.load_final imports, directly or indirectly
MODULES = ["data.py", "preprocess.py", "sasn.py", "train_transformer.py", "predict.py", "predict_file.py"]


def build(dst=os.path.join(SPACE, "src")):
    os.makedirs(dst, exist_ok=True)
    for m in MODULES:
        shutil.copy(os.path.join(ROOT, "src", m), dst)
    return dst


def selfcheck():
    import ast
    import tempfile
    d = build(os.path.join(tempfile.mkdtemp(), "src"))
    local = {m[:-3] for m in MODULES}
    for m in MODULES:  # every top-level import of a repo module must itself be copied
        tree = ast.parse(open(os.path.join(d, m), encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.col_offset == 0:
                repo_mod = os.path.exists(os.path.join(ROOT, "src", node.module + ".py"))
                assert not repo_mod or node.module in local, f"{m} imports {node.module}, which is not copied"
    for f in ("app.py", "requirements.txt", "README.md"):
        assert os.path.exists(os.path.join(SPACE, f)), f
    print("build_space.py self-check passed")


if __name__ == "__main__":
    if "--check" in sys.argv:
        selfcheck()
    else:
        print("copied to", build())
