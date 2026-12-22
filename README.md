# Energy-efficient AI agent for evidence-based network intrusion investigation

Command reference: set up, get the data, train the detector, create the cases, run an investigation on Groq,
look at the trace and verify it. All commands are typed by hand in a terminal.

Folder layout used in every command (everything is relative to `agent-harness/`):

```
nw-intrusion-detection/
    agent-harness/            code, .env, run results (runs/, exp/, demo/)
    agent-harness-compact/    copy of the code with reduced tool defaults (optional, for the comparison)
    netslabs/                 dataset and detector artifacts
        Network_Dataset.csv
        artifacts_strat/      stratified split
        artifacts_demo/       held-out attack types, plus cases.json (used for the experiment and the demo)
```

Contents: 1 Setup, 2 Dataset, 3 Train the detector, 4 Create the cases, 5 Run an investigation (Groq),
6 Look at a trace, 7 Verify a trace, 8 Troubleshooting.

---

## 1. Setup

```bash
cd nw-intrusion-detection/agent-harness
conda activate llm-env
pip install -r requirements_agent.txt
```

`requirements_agent.txt` lists pandas, numpy, scikit-learn, joblib, shap, requests, python-dotenv and, for the energy
indicator, codecarbon.

### Groq API key

Create a `.env` file in the `agent-harness` folder and put the key in it. The code loads it automatically.

```dotenv
GROQ_API_KEY=<paste-your-key-here>
```

Create it and keep it out of git:

```bash
nano .env                                  # paste the line above with your real key, save
echo '.env' >> .gitignore
git check-ignore -v .env                   # must print a line that names .gitignore
```

If you also run the compact configuration, `agent-harness-compact` needs its own copy of `.env`:

```bash
cp .env ../agent-harness-compact/.env
```

Never commit the key and never print it. Do not run `cat .env`, `env` or `printenv` anywhere you record the screen.

---

## 2. Dataset

Download the NetsLab-5GORAN-IDD dataset into the `netslabs` folder. With the Kaggle command-line tool
(needs a Kaggle account and an API token: Kaggle, Settings, "Create New Token", which downloads `kaggle.json`):

```bash
cd ../netslabs
pip install kaggle
mkdir -p ~/.kaggle && cp /path/to/kaggle.json ~/.kaggle/kaggle.json && chmod 600 ~/.kaggle/kaggle.json   # EDIT: path to your token
kaggle datasets download -d netslabdemo/netslab-5g-oran-idd
unzip netslab-5g-oran-idd.zip
ls -lh                                     # you need Network_Dataset.csv here (1,723,817 labelled flows)
cd ../agent-harness
```

Or download it in a browser from https://www.kaggle.com/datasets/netslabdemo/netslab-5g-oran-idd (also linked from
https://netslab.ucd.ie/netslab-5g-oran-idd/) and copy `Network_Dataset.csv` into `netslabs/`. If the file ends up in a
subfolder, change `DATA` in the next section. Do not commit the Kaggle token or the dataset.

Or you can download it using the command below inside the netslabs folder (point your kaggle cache location to the current folder before executing this command)

```bash
python download_data.py
```

---

## 3. Train the detector

Dataset path:

```bash
DATA="../netslabs/Network_Dataset.csv"
```

Check the exact attack-type names first (the hold-out command needs them):

```bash
python - <<'EOF'
import pandas as pd
d = pd.read_csv("../netslabs/Network_Dataset.csv",
                usecols=["attack_category", "attack_type"], low_memory=False)
print(d.groupby(["attack_category", "attack_type"]).size())
EOF
```

To train the detector, run either the stratified command or the holout command with your preferred split. To get the agent results, I used the stratified split.

`Important` - Run the commands below inside the `netslabs` folder

### 3.1 Stratified split (default)

```bash
python random_forrest_v1.py \
  --file "$DATA" \
  --label_col attack_category --benign_label benign \
  --attack_labels dos probe bruteforce \
  --max_per_class 100000 \
  --out_dir ../netslabs/artifacts_strat 
```

### 3.2 Hold-out attack types (used for the experiment and the demo)

This keeps `slowloris`, `portscan_udp` and `ftp` out of training, so the test split contains attack variants the
detector has never seen. The output folder is `artifacts_demo`

```bash
python random_forrest_v1.py \
  --file "$DATA" \
  --label_col attack_category --benign_label benign \
  --attack_labels dos probe bruteforce \
  --max_per_class 100000 \
  --split holdout_type --holdout_types slowloris portscan_udp ftp --seed 42 \
  --out_dir ../netslabs/artifacts_holdout
```

### 3.3 Check the artifacts

```bash
ls -lh ../netslabs/artifacts_demo
python -c "import json; m=json.load(open('../netslabs/artifacts_demo/metrics.json')); print(json.dumps(m, indent=1)[:1500])"
```

Each artifact folder contains `detector.joblib`, `meta.json`, `benign_reference_stats.json`, `metrics.json`,
`predictions_val.csv`, `predictions_test.csv`, `features_val.csv` and `features_test.csv`.

---

## 4. Create the cases

`make_cases.py` writes `cases.json` into the artifact folder. By default it makes `--n` flows per class (benign,
bruteforce, dos, probe), half classified correctly by the detector and half wrongly (`per_class-0 ...`), plus four
demo cases (`tool_failure_transient-0`, `tool_failure_permanent-0`, `invalid_input-0`, `budget-0`). Run it again
after every retrain.

```bash
python make_cases.py --art_dir ../netslabs/artifacts_demo --n 4 --seed 0
python run_investigation.py --art_dir ../netslabs/artifacts_demo --list
```

`--n 4` gives 16 `per_class` cases: 0-3 benign, 4-7 bruteforce, 8-11 dos, 12-15 probe, and in each group the first
two are classified correctly and the last two wrongly. Other options: `--scenarios per_class` (only those cases),
`--out path/to/other_cases.json` (do not overwrite the file you use for the experiment).

Compare the true label with the detector's prediction for every per-class case:

```bash
python -c "import pandas as pd, json; p=pd.read_csv('../netslabs/artifacts_demo/predictions_test.csv').set_index('row_id'); [print(c['case_id'], c['truth'], c['truth_subtype'], '->', p.loc[c['row_id']].pred_label) for c in json.load(open('../netslabs/artifacts_demo/cases.json')) if c['scenario']=='per_class']"
```

Find a flow in the original dataset: look up the case's `row_id` in `predictions_test.csv`; the row also holds the
`uid` (and the IPs), which you can search for in `Network_Dataset.csv`.

---

## 5. Run an investigation (Groq)

Run from `agent-harness`. Every run writes `<out_dir>/result.json` and `<out_dir>/traces/<case_id>.json`, and
validates the trace automatically.

```bash
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test \
  --case_id per_class-0 \
  --backend openai --provider Groq --model qwen/qwen3.8-27b \
  --extra_body '{"reasoning_effort":"none"}' \
  --temperature 0 --seed 0 \
  --max_tokens 1200 --max_seconds 600 \
  --tpm_limit 7000 --rpm_limit 9 \
  --energy --verify_reexecute \
  --out_dir runs/groq/per_class-0
```

To run another case, change the number in `--case_id` and in `--out_dir` (`per_class-0` to `per_class-15`).

What the arguments mean:

| Argument | Value | Reason |
|---|---|---|
| `--case_id` | `per_class-0` | which case of `cases.json` to investigate (`--list` shows them) |
| `--model` | `qwen/qwen3.8-27b` | Apache-2.0 open-weights model, served by Groq |
| `--extra_body` | `{"reasoning_effort":"none"}` | no hidden reasoning text, so replies stay short and parsable |
| `--temperature`, `--seed` | `0`, `0` | as repeatable as the provider allows (the provider can still vary) |
| `--max_tokens` | `1200` | reply limit per LLM call; the default (700) cut some answers off |
| `--max_seconds` | `600` | whole-investigation time limit; includes rate-limit waiting (default 180) |
| `--tpm_limit`, `--rpm_limit` | `7000`, `9` | stay below the account's per-minute limits so Groq does not return errors |
| `--energy` | | adds a modelled CPU+RAM energy figure for this process (CodeCarbon, country `LKA`) |
| `--verify_reexecute` | | after the run, re-executes every tool call and compares with the stored results |

Other ways to choose a flow (`...` stands for the remaining arguments from the command above):

```bash
python run_investigation.py --art_dir ../netslabs/artifacts_demo --scenario per_class --index 6 --backend openai --provider Groq ...   # 7th case of a scenario
python run_investigation.py --art_dir ../netslabs/artifacts_demo --row_id 28123 --backend openai --provider Groq ...                    # any flow in the pool, no case file
python run_investigation.py --art_dir ../netslabs/artifacts_demo --cases_file ../netslabs/artifacts_demo/other_cases.json --list       # another case file
```

### 5.1 Demo cases

These need no extra flags: the fault or the budget comes from the case.

```bash
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test --case_id tool_failure_transient-0 --backend openai --provider Groq --model qwen/qwen3.8-27b --extra_body '{"reasoning_effort":"none"}' --temperature 0 --seed 0 --max_tokens 1200 --max_seconds 600 --tpm_limit 7000 --rpm_limit 9 --energy --verify_reexecute --out_dir demo/tool_failure_transient-0
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test --case_id tool_failure_permanent-0 --backend openai --provider Groq --model qwen/qwen3.8-27b --extra_body '{"reasoning_effort":"none"}' --temperature 0 --seed 0 --max_tokens 1200 --max_seconds 600 --tpm_limit 7000 --rpm_limit 9 --energy --verify_reexecute --out_dir demo/tool_failure_permanent-0
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test --case_id invalid_input-0 --backend openai --provider Groq --model qwen/qwen3.8-27b --extra_body '{"reasoning_effort":"none"}' --temperature 0 --seed 0 --max_tokens 1200 --max_seconds 600 --tpm_limit 7000 --rpm_limit 9 --energy --verify_reexecute --out_dir demo/invalid_input-0
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test --case_id budget-0 --backend openai --provider Groq --model qwen/qwen3.8-27b --extra_body '{"reasoning_effort":"none"}' --temperature 0 --seed 0 --max_tokens 1200 --max_seconds 600 --tpm_limit 7000 --rpm_limit 9 --energy --verify_reexecute --out_dir demo/budget-0
```

| Case | Expected outcome |
|---|---|
| `tool_failure_transient-0` | `explain_prediction` fails once, the agent retries, the run completes |
| `tool_failure_permanent-0` | the tool is disabled after two failures, the run ends incomplete with the fallback `insufficient_evidence` |
| `invalid_input-0` | every tool errors (unknown `row_id`), the run ends incomplete with the fallback answer |
| `budget-0` | `max_tool_calls` is 2, the budget runs out, the run ends incomplete with the fallback answer |

Incomplete is the correct outcome for the last three, so do not discard them.

### 5.2 Reduced-evidence configuration (compact)

Run from the compact folder, writing into the baseline folder so both configurations sit side by side. Same
arguments, only the folder and `--out_dir` change:

```bash
cd ../agent-harness-compact
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test --case_id per_class-0 \
  --backend openai --provider Groq --model qwen/qwen3.8-27b --extra_body '{"reasoning_effort":"none"}' \
  --temperature 0 --seed 0 --max_tokens 1200 --max_seconds 600 --tpm_limit 7000 --rpm_limit 9 \
  --energy --verify_reexecute --out_dir ../agent-harness/exp/compact/r1/per_class-0
cd ../agent-harness
```

For the baseline side of a comparison use `--out_dir exp/baseline/r1/per_class-0` from `agent-harness`.

### 5.3 Quota and failed runs

- The free tier allows roughly 12 full runs a day (about 200K tokens). Run both configurations of a case on the same day.
- After each run, check how it ended:

```bash
python -c "import json; r=json.load(open('runs/groq/per_class-0/result.json')); print(r['status'], r['incomplete_reason'])"
```

- A run that ended with `llm_backend_error` (or a provider rate-limit stop) is not a model result. Move it aside and run it again:

```bash
mkdir -p exp/_discarded && mv runs/groq/per_class-0 exp/_discarded/per_class-0
```

- Do not rerun a case only because the answer was wrong or abstained: those are results.

### 5.4 Replay a recorded run (no API, no quota)

Re-runs an earlier run from its stored trace, using the model replies recorded in it instead of calling Groq:

```bash
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test \
  --case_id per_class-0 \
  --backend replay --replay_dir runs/groq/per_class-0/traces \
  --energy --out_dir runs_demo/replay/per_class-0
```

- The recorded replies and token counts come from runs/groq/per_class-0. The detector, tools, SHAP, retrieval, budgets, evidence IDs, hashes and validation all run live again, so the result is a new run folder in seconds.
- --case_id must be the case that was recorded in --replay_dir, and the artifacts must be the ones that made it.
- Check that it reproduced the original answer (only the run ID, backend line and timings differ)

If the code or data changed since the recording (for example a retrained detector), the replay stops with `replay exhausted: this run diverged`

---

## 6. Look at a trace

Replace the path with your run folder and case:

```bash
python show_trace.py runs/groq/per_class-0/traces/per_class-0.json                  # everything
python show_trace.py runs/groq/per_class-0/traces/per_class-0.json --only steps     # model turns, tool calls, call and evidence IDs
python show_trace.py runs/groq/per_class-0/traces/per_class-0.json --only final     # final assessment with citations
python show_trace.py runs/groq/per_class-0/traces/per_class-0.json --only validation
python show_trace.py runs/groq/per_class-0/traces/per_class-0.json --verify         # also runs the structural validation
python show_trace.py runs/groq/per_class-0/traces/per_class-0.json --no_color --width 100
```

Headline numbers of one run (status, calls, tokens, time):

```bash
python -c "import json; r=json.load(open('runs/groq/per_class-0/result.json')); print(r['status'], r['incomplete_reason']); print(json.dumps(r['metrics'], indent=1))"
```

Energy of one run (modelled CPU+RAM of this process, GPU excluded). Compare `cpu_energy_j`; `setup` is reported
separately from `investigation`:

```bash
python -c "import json; e=json.load(open('runs/groq/per_class-0/result.json'))['energy']; print(json.dumps(e['investigation'], indent=1)); print(json.dumps(e['setup'], indent=1)); print(e['method']['rapl_readable'], e['method']['nature'])"
```

---

## 7. Verify a trace

```bash
# one trace, structural checks only
python verify_trace.py runs/groq/per_class-0/traces/per_class-0.json

# one trace, plus re-execution of every tool call against the artifacts, plus a claim-vs-evidence review sheet
python verify_trace.py --run_dir runs/groq/per_class-0 --case per_class-0 \
  --art_dir ../netslabs/artifacts_demo --split test \
  --reexecute --review runs/groq/per_class-0/review.md --json runs/groq/per_class-0/validation.json

# every trace of a run folder
python verify_trace.py --run_dir runs/groq/per_class-0 --art_dir ../netslabs/artifacts_demo --split test
```

Checks: schema, integrity (SHA-256 of every stored result), required tools, evidence IDs and paths, citations, cache
reuse, narrative, and with `--reexecute` that every stored tool result can be reproduced. A passing check proves
traceability, not that the model's wording is correct: open `review.md` and compare each claim with the evidence next
to it.

---

## 8. Troubleshooting

| Symptom | What to do |
|---|---|
| `environment variable GROQ_API_KEY is not set` | check `.env` is in the folder you run from (the compact folder needs its own copy), or `export` the key for the session |
| `HTTP 429 ... provider asks to wait` | the daily quota is used up; stop, continue tomorrow, and set that run aside |
| `estimated request size ... exceeds the TPM limit` | lower `--max_tokens` or raise `--tpm_limit` to your real limit |
| run ends `time_budget_exhausted` | rate-limit waiting counts against `--max_seconds`; 600 is used in all commands here |
| run ends `llm_backend_error` | provider failure; set the run aside and repeat it |
| `row_id ... not found in the evaluation pool` | `cases.json` and the artifacts do not match; run `make_cases.py` again after a retrain |
| `trace valid False` | read the failed check names: `python show_trace.py <trace> --only validation` |
| Energy is `n/a` | install `codecarbon` and pass `--energy`; the figure is modelled CPU+RAM only, and LLM inference on Groq is outside it |
