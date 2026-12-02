# Evaluation day runbook (group 25)

The instructor gives `input.csv` (columns `Id`, `text`; 1,000 rows: 500 Hindi + 500 Bengali). We return
**`output_25.csv`** (columns `Id`, `label`): one row per input row, **the same Ids in the same order**, label `Favour`,
`Against` or `None` (or other names if asked; see "Label names" below).

Final model: `M5-xlmrL_D` in `models/final/` (or `models/M5-xlmrL_D/`, downloaded from the Drive folder in the README).

## 10 minutes before

1. Laptop on the charger; sleep and screen-off disabled; same Wi-Fi as the demo room, or a phone hotspot.
2. Open a terminal in the repository folder (activate the virtual environment if you use one) and start the app:
   ```powershell
   python deploy/run_local.py
   ```
   Wait for `model loaded on cuda in ... s`, then `PUBLIC URL: https://<random words>.trycloudflare.com`. The same URL
   is in `deploy/last_url.txt`. **Keep this window open**: closing it (or Ctrl+C) takes the link down, and every
   restart gives a new link. A new link can take about a minute before it opens (its name has to reach DNS first);
   "site can't be reached" in the first minute is normal.
3. Open the public link **on a phone (mobile data, not the laptop's Wi-Fi)**, type a comment in the *Single comment*
   tab, press *Classify*. You should see a label, three probabilities, a sarcasm probability and the script.
4. Optional full check (20 comments + a 1,000-row fake file through the public link; overwrites
   `deploy/share_test.json`, so do not commit it unless you want the new timings):
   ```powershell
   python deploy/test_share.py
   ```

## Producing output_25.csv: three ways

**A. Web app (what the evaluator sees).** Public link -> tab *CSV file* -> upload `input.csv` -> leave the label
names as `Favour,Against,None` -> *Predict all rows* -> download `output_25.csv`.

**B. API** (from any machine with `pip install gradio_client`):
```python
from gradio_client import Client, handle_file
c = Client("https://<link>.trycloudflare.com")
print(c.predict("ये सब मीडिया का ड्रामा है", api_name="/classify"))
path = c.predict(handle_file("input.csv"), "Favour,Against,None", api_name="/predict_csv")   # local path of output_25.csv
```

**C. Command line on the laptop** (no web server needed; this is also the backup):
```powershell
python src/predict_file.py --input input.csv --out output_25.csv
```

**Label names.** If the instructor wants different names, give them in the order Favour, Against, None:
`--labels FAVOR,AGAINST,NONE` on the command line, the *Label names* box in the web app, or the second argument of
`/predict_csv` in the API.

## Check the file before handing it in

```powershell
python -c "import sys; sys.path.insert(0, 'src'); import pandas as pd; from predict_file import read_input; ids, _ = read_input('input.csv'); b = pd.read_csv('output_25.csv', dtype=str, keep_default_na=False); assert b.columns.tolist() == ['Id', 'label'] and b.Id.tolist() == ids; print('OK', len(ids), 'rows', b.label.value_counts().to_dict())"
```
It must print `OK 1000 rows ...`. Ids are read as text, so `001`, `1e5` or `NA` stay exactly as given.

## If something fails

| Problem | Fix |
|---|---|
| No `PUBLIC URL` line | Ctrl+C and run `python deploy/run_local.py` again (cloudflared output is in `deploy/cloudflared.log`). |
| `cloudflared not found` | `winget install --id Cloudflare.cloudflared -e`, open a new terminal, start again. |
| The link stops working | The laptop slept or the terminal closed: restart `run_local.py` and share the **new** link. |
| No public link at all (network) | Use way **C** on the laptop and hand in `output_25.csv` directly (USB, email or Drive). Show the web app on the laptop's local URL (printed as `local:` and in `deploy/last_url.txt`). |
| No GPU | Everything still runs on the CPU, only slower (see timings). |

`--gradio-share` exists but does not work on this laptop: Windows Defender blocks Gradio's tunnel program. Do not
change security settings to get around it.

## Expected timings (measured, saved files)

| What | Time | Source |
|---|---|---|
| 20 single comments through the public link | 7.9 s in total | `deploy/share_test.json` |
| 1,000-row input.csv through the public link | 6.5 s | `deploy/share_test.json` |
| 1,000 rows, command line, laptop GPU | 27.1 s (including model loading) | `deploy/cli_test.txt` |
| 1,000 rows, CPU only, 24 threads | 166.8 s | `outputs/final/cpu_benchmark.json` |
