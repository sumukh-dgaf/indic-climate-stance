"""Host the demo from this laptop: python deploy/run_local.py

Loads models/final/ once (GPU if available, else CPU), starts the Gradio app (web interface + API), then opens a free
Cloudflare quick tunnel (cloudflared) to it and prints the public https://*.trycloudflare.com URL. Both URLs are also
written to deploy/last_url.txt. The public link works only while this process runs; Ctrl+C stops the app and the tunnel.
  --gradio-share   use Gradio's own share link instead of cloudflared (blocked by Windows Defender on this laptop)
Self-check (no model, no network): python deploy/run_local.py --check
"""
import os
import re
import shutil
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.join(HERE, "last_url.txt")
URL = re.compile(r"https://[-a-z0-9]+\.trycloudflare\.com")
CLOUDFLARED = [shutil.which("cloudflared") or "", r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
               r"C:\Program Files\cloudflared\cloudflared.exe"]


def log_urls(local, public, path=LOG):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}\nlocal: {local}\npublic: {public}\n"
    open(path, "w", encoding="utf-8").write(line)
    return line


def find_url(line):
    m = URL.search(line)
    return m.group(0) if m else None


def start_tunnel(local_url, timeout=90):
    """Start a Cloudflare quick tunnel to local_url; return (process, public URL). Its log is drained in a thread."""
    exe = next((p for p in CLOUDFLARED if p and os.path.exists(p)), None)
    if exe is None:
        sys.exit("cloudflared not found: winget install --id Cloudflare.cloudflared -e   (or use --gradio-share)")
    # http2 over TCP: QUIC (UDP) is blocked on this network (cloudflared precheck: "QUIC connection failed")
    proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", local_url], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    found, url = threading.Event(), []

    def drain():  # cloudflared logs to stderr; reading it all also keeps the pipe from filling up
        with open(os.path.join(HERE, "cloudflared.log"), "w", encoding="utf-8") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                u = find_url(line)
                if u and not url:
                    url.append(u)
                    found.set()

    threading.Thread(target=drain, daemon=True).start()
    if not found.wait(timeout):
        proc.terminate()
        sys.exit(f"cloudflared gave no public URL within {timeout} s")
    return proc, url[0]


def main():
    sys.path.insert(0, os.path.join(HERE, "space"))
    import app  # loads the model once
    use_gradio = "--gradio-share" in sys.argv
    _, local, public = app.demo.queue().launch(share=use_gradio, prevent_thread_lock=True)
    tunnel = None
    if not use_gradio:
        tunnel, public = start_tunnel(local.rstrip("/"))
    app.SHARE_URL = public or ""
    print(log_urls(local, public), flush=True)
    print(f"PUBLIC URL: {public}\nThe public link is live only while this window stays open. Ctrl+C to stop.", flush=True)
    try:
        while tunnel is None or tunnel.poll() is None:
            time.sleep(1)
        print("cloudflared exited: the public link is down (restart this script)", flush=True)
    except KeyboardInterrupt:
        print("stopping...", flush=True)
    finally:
        if tunnel and tunnel.poll() is None:
            tunnel.terminate()
            try:
                tunnel.wait(10)
            except subprocess.TimeoutExpired:
                tunnel.kill()
        app.demo.close()


def selfcheck():
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "u.txt")
    log_urls("http://127.0.0.1:7860/", "https://abc-def.trycloudflare.com", p)
    t = open(p, encoding="utf-8").read()
    assert "local: http://127.0.0.1:7860/" in t and "public: https://abc-def.trycloudflare.com" in t
    sample = "2026-12-02T10:00:00Z INF |  https://quiet-river-1a2b.trycloudflare.com                    |"
    assert find_url(sample) == "https://quiet-river-1a2b.trycloudflare.com"
    assert find_url("INF Requesting new quick Tunnel on trycloudflare.com...") is None  # no https URL yet
    print("run_local.py self-check passed")


if __name__ == "__main__":
    selfcheck() if "--check" in sys.argv else main()
