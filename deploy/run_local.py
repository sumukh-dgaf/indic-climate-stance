"""Host the demo from this laptop: python deploy/run_local.py

Loads models/final/ once (GPU if available, else CPU), starts the Gradio app with a public share link, prints the local
and public URLs and writes both to deploy/last_url.txt. The public link works only while this process runs.
Self-check (no model, no network): python deploy/run_local.py --check
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "last_url.txt")


def log_urls(local, public, path=LOG):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}\nlocal: {local}\npublic: {public}\n"
    open(path, "w", encoding="utf-8").write(line)
    return line


def main():
    sys.path.insert(0, os.path.join(HERE, "space"))
    import app  # loads the model once
    _, local, public = app.demo.queue().launch(share=True, prevent_thread_lock=True)
    app.SHARE_URL = public or ""
    print(log_urls(local, public), flush=True)
    print("The public link is live only while this window stays open. Ctrl+C to stop.", flush=True)
    app.demo.block_thread()


def selfcheck():
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "u.txt")
    log_urls("http://127.0.0.1:7860/", "https://abc.gradio.live", p)
    t = open(p, encoding="utf-8").read()
    assert "local: http://127.0.0.1:7860/" in t and "public: https://abc.gradio.live" in t
    print("run_local.py self-check passed")


if __name__ == "__main__":
    selfcheck() if "--check" in sys.argv else main()
