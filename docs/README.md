# Energy-efficient AI agent for evidence-based network intrusion investigation

Dineth Udugamasooriya

A security analyst needs more than an attack label to act on an intrusion alert. They need to know which observations
support it, how sure the system is, and what to do next. Large language model (LLM) agents can gather and explain
more, but an agent that answers from its own memory can state attack details that nobody checked.

This project is an agent that investigates one network flow at a time and reaches a verdict **only through tool
calls**. Every claim in its final answer must cite an observation that a tool actually returned. Every call, result and
citation is recorded in a hashed trace that a separate program (`verify_trace.py`) can check.

## Contents

1. [Repository layout](#1-repository-layout)
2. [Background](#2-background)
3. [Intrusion detection model](#3-intrusion-detection-model)
    - [3.1 Attack-type holdout split](#31-attack-type-holdout-split)
4. [Agent harness](#4-agent-harness)
5. [Investigation loop](#5-investigation-loop)
6. [System prompt and how it is populated](#6-system-prompt-and-how-it-is-populated)
7. [Evidence IDs: creation and verification](#7-evidence-ids-creation-and-verification)
8. [Energy measurement](#8-energy-measurement)
9. [Results](#9-results)
10. [Reading a run: `result.json` and the trace file](#10-reading-a-run-resultjson-and-the-trace-file)
11. [Reproduce](#11-reproduce)
12. [Conclusion and limitations](#12-conclusion-and-limitations)
13. [References](#references)
14. [Appendix: experiment conditions](#appendix-experiment-conditions)

---

## 1. Repository layout

```
nw-intrusion-detection/
    README.md                         command reference
    requirements.txt
    docs/
        README.md                     this document
        diagrams/                     figures used in this document
    netslabs/                         detector training
        download_data.py              downloads the dataset with kagglehub
        random_forrest_v1.py          trains the detector used in this project
        artifacts_demo/               stratified split: detector outputs + cases.json (used by every agent run)
        artifacts_demo_holdout/       attack-type holdout split (slowloris, portscan_udp, ftp unseen in training)
    agent-harness/                    baseline agent
        agent_harness.py              investigation loop, budgets, LLM backends, final-answer validation, trace writer
        agent_tools.py                Toolbox: the four tools, argument validation, evidence indexing, hashing
        run_investigation.py          runs ONE investigation, verifies its trace, writes result.json
        verify_trace.py               structural trace checks, re-execution, claim-vs-evidence review sheet
        make_cases.py                 writes cases.json (per-class cases + controlled-experiment cases)
        energy.py                     CodeCarbon energy indicator (--energy)
        resources.py                  CPU time and peak memory of the process
        knowledge_passages.jsonl      local knowledge base (16 passages) searched by the retriever
        exp/baseline/r1/<case>/       recorded baseline runs
        exp/compact/r1/<case>/        recorded compact runs
        demo/<case>/                  recorded controlled experiments
    agent-harness-compact/            same code, reduced tool-output defaults (Section 4.3)
```

The other scripts in `netslabs/` (`part1_train_detector.py`, `eda.py`, `inspect_*.py`) and `make_cases_v2.py` are
earlier versions and exploration scripts; they are not needed to reproduce the results.

`detector.joblib` is not in the repository (`*.joblib` is in `.gitignore`). To run new investigations, re-run
`--verify_reexecute`, or replay a run, first train the detector (Section 11.3).

---

## 2. Background

**Attack data.** The detector is trained on the NetsLab 5G O-RAN intrusion detection dataset, recorded on a live 5G
O-RAN testbed with real user equipment [1]. Flows labelled benign, probe, dos and bruteforce are used.

- **Probe:** service discovery, where an adversary looks for services running on remote hosts [2]. In flow records
  this often appears as one source connecting to many ports or hosts with almost no data transferred.
- **DoS:** network DoS exhausts bandwidth [4]. Endpoint DoS exhausts system resources such as connection state [3].
  Flood attacks produce high packet volumes and rates. Slow, low-rate attacks hold long-lived or half-open connections.
- **Brute force:** repeated password guessing [5], seen as many short, similar connections from one source to an
  authentication service.

**LLM-based investigation.** The LLM chooses tools and uses the returned evidence to guide its next step, following
ReAct, where a model alternates between reasoning and actions [6]. The local passage search follows the
retrieval-augmented generation (RAG) pattern [7].

**Explaining model predictions.** SHAP assigns an importance value to each feature of one prediction [8]. TreeExplainer
computes these values for tree models from their internal structure [9]. For this Random Forest, contributions are in
class-probability units: the base value plus the feature contributions equals the predicted class score. SHAP explains
the detector's behaviour, not the attack, so its output is treated only as evidence about the detector.

---

## 3. Intrusion detection model

A multi-class Random Forest labels each flow as **benign**, **dos**, **probe** or **bruteforce** (the
`attack_category` column). It is trained by [`netslabs/random_forrest_v1.py`](../netslabs/random_forrest_v1.py).

![Machine learning model pipeline](diagrams/fig1_ml_pipeline.png)

*Figure 1 – Machine learning model pipeline*

**Preparation**

- Placeholder tokens (`-`, `(empty)`) and infinite values are treated as missing, and fully empty columns are removed.
- **Leakage control:** six columns are dropped. `attack_category`, `attack_type` and `traffic_type` reveal the label
  directly. `src_ip`, `dst_ip` and `uid` could act as shortcuts, letting the model memorise hosts instead of learning
  traffic behaviour.
- Exact duplicate feature vectors with the same label are removed, so identical flows cannot appear in both training
  and test data.
- Each class is capped at 100,000 flows by evenly spaced sampling. DoS and probe are reduced to the cap; all unique
  benign and bruteforce flows are kept.

**Features.** 20 features: 16 numeric (ports, duration, byte and packet counts, HTTP and file-transfer indicators) and 4
categorical (`proto`, `service`, `conn_state`, `history`). Numeric features are median-imputed and standardised.
Categorical features are ordinal-encoded; categories not seen in training map to −1. All preprocessing is fitted on
the training split only and saved with the classifier as one pipeline.

**Split.** 60/20/20 train/validation/test (189,192 / 63,064 / 63,065 flows, seed 42), stratified on the fine-grained
`attack_type` so every attack sub-type has the same share in each set. Together with the per-class cap, this stops any
class or sub-type from dominating training.

**Model selection.** `class_weight="balanced"` offsets the smaller bruteforce class. Twelve configurations are fitted on
the training set (`n_estimators` ∈ {100, 200}, `max_depth` ∈ {15, 20, None}, `min_samples_leaf` ∈ {1, 2},
`max_features` = sqrt) and the one with the best validation macro-F1 is kept: 200 trees, unlimited depth,
`min_samples_leaf` = 2 (validation macro-F1 0.906). The test set is used once, for that model only.

**Artifacts** written to the output folder: `detector.joblib`, `meta.json`, `metrics.json`,
`benign_reference_stats.json` (benign feature statistics from the training split, used by `inspect_traffic`),
`predictions_{val,test}.csv` and `features_{val,test}.csv`.

### 3.1 Attack-type holdout split

The stratified split puts flows of every attack type in training and test. Deduplication removes identical flows, but
near-identical flows of the same attack session can still land on both sides, so the test set never contains a truly
new attack. The holdout split checks how the detector behaves on attack types it has never seen. The stratified model
is still the one the agent uses; the holdout model is an evaluation only.

**How it is built** (`--split holdout_type` in `random_forrest_v1.py`):

1. One attack type per class is held out: `slowloris` (dos), `portscan_udp` (probe) and `ftp` (bruteforce).
2. Every flow of those types is removed before splitting and added only to the test set.
3. The remaining flows are split 60/20/20 as before, stratified on `attack_type`.
4. Preparation, features, the hyperparameter grid and selection on validation macro-F1 are unchanged.

| Set | Flows | Contents |
|---|---|---|
| Training | 164,676 | seen types only |
| Validation | 54,892 | seen types only |
| Test | 95,753 | 54,893 seen-type flows + 40,860 unseen (`slowloris` 15,014, `portscan_udp` 12,275, `ftp` 13,571) |

The selected model has 100 trees, unlimited depth and `min_samples_leaf` = 1. Holding out `ftp` leaves `ssh` as the
only bruteforce type in training.

**Results** ([`artifacts_demo_holdout/metrics.json`](../netslabs/artifacts_demo_holdout/metrics.json),
[`predictions_test.csv`](../netslabs/artifacts_demo_holdout/predictions_test.csv)):

| Metric | Validation (seen types) | Test, seen types only | Test, all |
|---|---|---|---|
| Accuracy | 0.948 | 0.949 | 0.565 |
| Macro F1 | 0.893 | 0.892 | 0.524 |

On the types it was trained on, the holdout model performs about as well as the stratified one. The drop in the full
test set comes entirely from the three unseen types.

Predicted class of the unseen test flows (rows = held-out type):

| Held-out type (true class) | → benign | → bruteforce | → dos | → probe | Flagged as an attack | Correct class |
|---|---|---|---|---|---|---|
| `slowloris` (dos) | 2,288 | 261 | 417 | 12,048 | 84.8% | 2.8% |
| `portscan_udp` (probe) | 7,912 | 3,959 | 4 | 400 | 35.5% | 3.3% |
| `ftp` (bruteforce) | 10,721 | 1,167 | 255 | 1,428 | 21.0% | 8.6% |

- **`slowloris`** is still raised as an attack 84.8% of the time, but mostly as probe, rarely as dos.
- **`portscan_udp`** and **`ftp`** are mostly labelled benign, so most of these attacks would pass without an alert.
- **Seen types** are flagged as attacks 93–100% of the time (dos and probe types) and 67.6% for `ssh`. The benign
  false-positive rate is 4.9%.
- As a binary attack-vs-benign detector on the full test set, precision is 0.985, recall 0.712 and ROC-AUC 0.967.

The detector recognises attacks it has seen variants of, and largely misses new variants. That is the gap the
agent's extra evidence (traffic statistics, same-source context and security guidance) is meant to cover.

---

## 4. Agent harness

![High-level architecture of the agent](diagrams/fig2_agent_architecture.png)

*Figure 2 – High-level architecture of the agent*

### 4.1 Tools

The four tools are methods of one `Toolbox` class in [`agent_tools.py`](../agent-harness/agent_tools.py). Each tool except
the retriever works on one flow of the evaluation pool (the test split), identified by its `row_id`. The tools run
locally; their results are sent to the hosted LLM as part of the conversation. Ground-truth columns (`true_label`,
`attack_type`, `attack_category`, `traffic_type`) are never given to the agent.

| Tool | What it returns | Arguments (baseline defaults) |
|---|---|---|
| `run_intrusion_detector` | predicted class, per-class scores, margin to the runner-up, `low_confidence` flag (top score < 0.6 or margin < 0.2), model id | `row_id` |
| `inspect_traffic` | the flow record, its categorical values, numeric features compared with the benign reference (z-score, outside benign p01–p99), and optional aggregate statistics of pool flows from the same `src_ip` | `row_id`, `include_context` = true, `top_k` = 8 (1–16) |
| `explain_prediction` | local SHAP (TreeExplainer) contributions for a target class (default: the predicted class) | `row_id`, `target_class`, `top_k` = 8 (1–16) |
| `retrieve_security_knowledge` | top passages from [`knowledge_passages.jsonl`](../agent-harness/knowledge_passages.jsonl) by TF-IDF (1–2-gram) cosine similarity, each with `passage_id`, title and URL | `query` (≤ 200 chars), `k` = 3 (1–5) |

The knowledge base has 16 short passages written for this project, each summarising a public source: MITRE ATT&CK
(T1046, T1595, T1110, T1498, T1499), the Nmap reference guide (SYN scan, UDP scan, OS detection), Zeek `conn.log`
(`conn_state` codes, `history`), RFC 4987, NIST SP 800-94, Cloudflare (Slowloris), CISA (DoS) and the dataset page.

### 4.2 What happens on every tool call

1. **validate:** check the arguments against the tool's JSON schema. Unknown, missing, mistyped or out-of-range
   arguments raise a `ToolError`, recorded as a rejected call. Defaults are filled in.
2. **execute:** run the tool, then convert numpy values to JSON-safe values rounded to 6 decimals.
3. **evidence_index:** split the result into citable observations. Each gets an ID `cN.En` and a JSON-pointer path into
   the stored result.
4. **store:** keep the result with its SHA-256 hash under the call ID `cN`, so `verify_trace.py` can check that
   citations resolve and nothing was altered.

An identical successful call (same tool, same normalised arguments) is not executed again: the earlier result is reused
and the call is marked `cached` with `cached_from`. Cached calls do not count against the tool-call budget.

### 4.3 Baseline and compact configurations

`agent-harness-compact/` is a copy of the baseline whose only functional change is in the tool schemas of
`agent_tools.py`. Smaller defaults mean shorter tool results and fewer tokens per turn.

| Argument | Baseline | Compact |
|---|---|---|
| `inspect_traffic.include_context` | default `true` | default `false` |
| `inspect_traffic.top_k` | default 8, range 1–16 | default 1, range 1–1 |
| `explain_prediction.top_k` | default 8, range 1–16 | default 1, range 1–1 |
| `retrieve_security_knowledge.k` | default 3, range 1–5 | default 1, range 1–1 |

The compact `agent_harness.py` and `run_investigation.py` only remove progress messages printed to the console.

---

## 5. Investigation loop

`Investigator.run()` in [`agent_harness.py`](../agent-harness/agent_harness.py) drives one investigation. The model picks
the tool order, the arguments and any follow-up calls. The harness only validates, executes, enforces budgets and
records.

```mermaid
flowchart TD
    S["Start: system prompt + ALERT message with the row_id"] --> B{"Budget left?<br/>time, LLM turns, tokens"}
    B -- no --> OUT
    B -- yes --> L["LLM call (one turn)"]
    L -- request failed --> OUT
    L --> P{"Parse ONE JSON object"}
    P -- unparsable --> IV["INVALID_OUTPUT message<br/>invalid_actions + 1"] --> B
    P -- "action = tool" --> V{"Validate tool name and args"}
    V -- invalid --> RJ["TOOL_RESULT ok=false<br/>invalid_actions + 1"] --> B
    V -- valid --> D{"Tool disabled?"}
    D -- yes --> RJ2["TOOL_RESULT ok=false<br/>tool_disabled"] --> B
    D -- no --> C{"Identical earlier<br/>successful call?"}
    C -- yes --> CH["Reuse result, mark cached"] --> FB
    C -- no --> TB{"Tool-call budget left?"}
    TB -- no --> TBX["TOOL_BUDGET_EXHAUSTED<br/>model must answer now"] --> B
    TB -- yes --> X["Execute tool<br/>evidence IDs cN.En + SHA-256"]
    X -- fails --> F["TOOL_RESULT ok=false<br/>2 failures: tool disabled"] --> B
    X -- ok --> FB["TOOL_RESULT + evidence list<br/>+ BUDGET (calls and turns left)"] --> B
    P -- "action = final" --> FV{"Assessment valid and every<br/>available required tool succeeded?"}
    FV -- "no, rejections left" --> FR["FINAL_REJECTED + reasons"] --> B
    FV -- "yes, or no rejections left" --> ACC["Accept final answer"] --> OUT
    OUT["Outcome: agent answer or harness fallback<br/>status completed / incomplete"] --> T["Write traces/case_id.json"]
    T --> R["run_investigation.py: verify trace, write result.json"]
```

**Budgets** (`Budget` in `agent_harness.py`; the first four can be changed on the command line, and a case can
override them):

| Budget | Default | Effect when reached |
|---|---|---|
| `max_tool_calls` | 10 | executed calls only; next tool request gets `TOOL_BUDGET_EXHAUSTED` |
| `max_llm_calls` | 14 | stops with `llm_call_budget_exhausted` |
| `max_total_tokens` | 24,000 | checked before each turn (tokens so far + estimated prompt + `max_tokens`); stops with `token_budget_exhausted` |
| `max_seconds` | 180 (600 in all recorded runs) | stops with `time_budget_exhausted`; includes time spent waiting for the provider's quota |
| `max_failures_per_tool` | 2 | the tool is disabled for the rest of the run |
| `max_invalid_actions` | 3 | more than this stops with `too_many_invalid_actions` |
| `max_final_rejections` | 2 | after this, the next final answer is accepted as it is |
| `max_result_chars` | 3,500 | tool results shown to the model are cut here (the trace keeps the full result) |

**How a run ends**

- **completed:** the agent's final answer was valid and every required tool (all four) had a successful executed call.
- **incomplete:** a budget ran out, the backend failed, a required tool is missing, or the answer was invalid.
  `incomplete_reason` says which, for example `tool_call_budget_exhausted` or
  `required_tool_unavailable:explain_prediction`.
- **Harness fallback:** if no valid final answer exists, the harness writes one itself: verdict
  `insufficient_evidence`, confidence low, citing the detector call if there was one, and recommending escalation to a
  human analyst. `generated_by` is then `harness_fallback` instead of `agent`.

After `TOOL_BUDGET_EXHAUSTED`, another tool request ends the run (`tool_call_budget_exhausted`), and the next final
answer is accepted without further rejection. More than three unparsable replies or invalid tool calls end the run
with `too_many_invalid_actions`.

A run can be incomplete and still carry the agent's own answer. For example, if a required tool was disabled, the
agent's valid answer is kept, but the status is incomplete.

---

## 6. System prompt and how it is populated

The prompt is `SYSTEM_TEMPLATE` in [`agent_harness.py`](../agent-harness/agent_harness.py) (prompt version `v2`).
`build_system_prompt(toolbox, budget)` fills in four placeholders once, when the `Investigator` is created:

| Placeholder | Replaced with | Source |
|---|---|---|
| `__CLASSES__` | `benign\|bruteforce\|dos\|probe` | `toolbox.classes`, the classes of the loaded detector (`rf.classes_`) |
| `__TOOLS__` | one JSON line per tool | `toolbox.specs`: name, description, `required`, and for each argument only `type`, `enum`, `default` and `description` |
| `__MAXTOOLS__` | e.g. `10` | `budget.max_tool_calls` (after any case override) |
| `__MAXTURNS__` | e.g. `14` | `budget.max_llm_calls` |

The prompt is built from the live toolbox and budget. That means a different detector, a changed tool schema, or the
compact defaults change the prompt automatically. Argument ranges (`minimum`, `maximum`, `maxLength`) are **not**
copied into the prompt; they are only enforced when a call is validated.

Template outline (placeholders in bold):

> You are a network-security investigation agent supporting a 5G O-RAN security analyst.
> OBJECTIVE: decide whether the flow is benign or an intrusion and which attack family (classes: **`__CLASSES__`**),
> justified only with evidence returned by your tools.
> TOOLS (one call per turn): **`__TOOLS__`**
> HOW TO WORK: call every tool at least once before answering; make extra calls when evidence conflicts, otherwise
> answer `insufficient_evidence`; the detector can be wrong on unseen variants; on `ok=false` fix the arguments or
> continue; never invent tool results; at most **`__MAXTOOLS__`** tool calls and **`__MAXTURNS__`** turns.
> OUTPUT: exactly one JSON object, either a tool call or a final assessment; every evidence item must cite an
> `evidence_id` received in a `TOOL_RESULT`.

One rendered `__TOOLS__` line (baseline):

```json
{"name": "inspect_traffic", "description": "Retrieve the flow record and compute statistics: observed feature values vs the benign reference (training data) and aggregate stats of other pool flows from the same source IP.", "args": {"row_id": {"type": "integer", "description": "row_id of the flow under investigation"}, "include_context": {"type": "boolean", "default": true, "description": "add same-source-IP aggregate statistics"}, "top_k": {"type": "integer", "default": 8, "description": "number of most-deviating features to return"}}, "required": ["row_id"]}
```

**Messages that follow the system prompt**

| Message | Role | Content |
|---|---|---|
| Alert | user | `ALERT <case_id>: an intrusion-detection alert was raised for the network flow with row_id=<row_id>. Investigate it and produce the final assessment.` |
| Model turn | assistant | one JSON object (`<think>…</think>` blocks are stripped) |
| Tool result | user | `TOOL_RESULT {call_id, tool, ok, evidence:[{id, kind, summary}], result}` and `BUDGET {"tool_calls_left", "turns_left"}` |
| Invalid reply | user | `INVALID_OUTPUT (<reason>). Reply with exactly one JSON object as specified.` |
| Early or invalid final answer | user | `FINAL_REJECTED: <reasons>. Continue the investigation.` |
| Tool budget used up | user | `TOOL_BUDGET_EXHAUSTED: no tool calls left. Give your final answer now …` |

The exact prompt used in a run is stored in its trace under `system_prompt`, together with `config.prompt_version`.

---

## 7. Evidence IDs: creation and verification

**Creation.** Each tool call gets a call ID (`c1`, `c2`, …). Each citable observation in its result gets an evidence
ID built from it (`c3.E1`, `c3.E2`, …), with a `kind`, a JSON-pointer `path` into the stored result and a one-line
`summary`.

![Evidence ID creation](diagrams/fig3_evidence_id_creation.png)

*Figure 3 – Evidence ID creation*

| Tool | Evidence items (`kind` → `path`) |
|---|---|
| `run_intrusion_detector` | `prediction` → whole result |
| `inspect_traffic` | `record` → `/record_id`, `categorical_values` → `/categorical_values`, `benign_comparison` → whole result, `source_context` → `/context_same_src_ip` (when requested) |
| `explain_prediction` | `explanation` → whole result |
| `retrieve_security_knowledge` | `passage` → `/passages/<i>`, one per passage |

**Verification.** The harness rejects a final answer that cites an ID it never issued, or a non-`insufficient_evidence`
verdict with no grounded evidence item. After the run, `verify_trace.py` repeats the checks from the saved trace. A
valid trace shows that citations resolve to stored results, not that each sentence is true.

![Evidence ID verification](diagrams/fig4_evidence_id_verification.png)

*Figure 4 – Evidence ID verification*

`verify_trace.py` checks:

| Check | Fails when |
|---|---|
| `schema` | a call misses required fields, IDs repeat, timestamps are unparsable or end before they start |
| `integrity` | a stored result no longer matches its SHA-256 |
| `required_tools` | status is `completed` but a required tool has no successful executed call, or an incomplete run declares the wrong missing tools |
| `evidence` | an evidence ID is not attached to a successful executed call, or its path does not resolve |
| `citations` | a cited ID does not resolve, its `call_id` does not match, or a verdict cites nothing |
| `cache` | a cached call does not point to an earlier identical call with the same result hash |
| `narrative` | the summary, findings or recommended action name a tool that never succeeded |
| `reexecute` (optional) | re-running a call with the recorded arguments gives a different result |
| warning: numbers | a decimal number in a finding does not appear in the cited evidence |

---

## 8. Energy measurement

Energy per investigation is estimated with CodeCarbon [10] in process mode (`energy.py`, enabled with `--energy`). It
samples power at a fixed interval and integrates over time: Energy = Power × Time. The interval is 1 s
(`measure_power_secs`; CodeCarbon's default is 15 s) because runs last minutes, not hours.

E_total = E_cpu + E_ram. GPU energy is excluded: the LLM is not hosted locally and the harness does not use the GPU.
Energy converts to emissions as kgCO₂eq = E × C, where C is the carbon intensity of the country (`LKA`). Energy is
reported in joules (1 kWh = 3.6 × 10⁶ J).

Read it from `result.json` → `energy.investigation` (and `energy.setup` for loading the toolbox), or from the console
line printed at the end of a run.

Points to keep in mind when comparing runs:

- The figures are **modelled**, not measured, and cover only this Python process. LLM inference on Groq, the network,
  disk and cooling are outside the boundary.
- RAM power is modelled as a floor of about 10 W, so `ram_energy_j` ≈ 10 W × duration and follows elapsed time.
  **`cpu_energy_j` is the part that reflects the work done.**
- In the recorded runs, 86–97% of each investigation's wall time was spent waiting for the provider's per-minute
  quota (`metrics.wait_seconds`). Total energy therefore mostly measures waiting.

---

## 9. Results

### 9.1 Intrusion detection model

Source: [`netslabs/artifacts_demo/metrics.json`](../netslabs/artifacts_demo/metrics.json). Test macro-F1 0.904, accuracy
0.939. Validation and test differ by less than 0.002 on every metric, so model selection did not overfit the
validation set.

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 0.940 | 0.939 |
| Macro precision | 0.899 | 0.897 |
| Macro recall | 0.916 | 0.915 |
| Macro F1 | 0.906 | 0.904 |

| Class | Precision | Recall | F1 | Support (test) |
|---|---|---|---|---|
| benign | 0.904 | 0.909 | 0.906 | 17,407 |
| bruteforce | 0.688 | 0.809 | 0.744 | 5,657 |
| dos | 0.996 | 0.968 | 0.982 | 20,001 |
| probe | 0.998 | 0.972 | 0.985 | 20,000 |

Confusion matrix on the test set (rows = true, columns = predicted):

| True \ Predicted | benign | bruteforce | dos | probe |
|---|---|---|---|---|
| **benign** | 15,816 | 1,524 | 48 | 19 |
| **bruteforce** | 1,057 | 4,577 | 13 | 10 |
| **dos** | 348 | 281 | 19,363 | 9 |
| **probe** | 274 | 266 | 14 | 19,446 |

DoS and probe are detected almost perfectly (F1 above 0.98). Most errors are between benign and bruteforce. 1,524
benign flows are labelled bruteforce and 1,057 bruteforce flows are labelled benign. That gives bruteforce the lowest
F1 (0.744), driven mainly by its precision of 0.688.

On the attack-type holdout split, test macro-F1 falls to 0.524, entirely because of the three unseen types
([Section 3.1](#31-attack-type-holdout-split)).

### 9.2 Agent: baseline vs compact

Cases come from [`netslabs/artifacts_demo/cases.json`](../netslabs/artifacts_demo/cases.json). `make_cases.py --n 4
--seed 0` picks four flows per class: the first two classified correctly by the detector and the last two wrongly.
`per_class-14` and `per_class-15` were then replaced by hand with two other probe flows of the same sub-types
(row_id 57543 and 83625) that the detector labels benign, so that each attack class has two flows the detector
misses as benign. `per_class-2` and `per_class-3` (benign flows the detector labels bruteforce) were not run. Click a
verdict to open its trace.

| Case | True class (sub-type) | Detector | Baseline verdict | Compact verdict |
|---|---|---|---|---|
| per_class-0 | benign | benign | [benign (high)](../agent-harness/exp/baseline/r1/per_class-0/traces/per_class-0.json) | [benign (high)](../agent-harness/exp/compact/r1/per_class-0/traces/per_class-0.json) |
| per_class-1 | benign | benign | [benign (high)](../agent-harness/exp/baseline/r1/per_class-1/traces/per_class-1.json) | [benign (high)](../agent-harness/exp/compact/r1/per_class-1/traces/per_class-1.json) |
| per_class-4 | bruteforce (ftp) | bruteforce | [bruteforce (medium)](../agent-harness/exp/baseline/r1/per_class-4/traces/per_class-4.json) | [insufficient_evidence (low)](../agent-harness/exp/compact/r1/per_class-4/traces/per_class-4.json) ᵃ |
| per_class-5 | bruteforce (ssh) | bruteforce | [insufficient_evidence (low)](../agent-harness/exp/baseline/r1/per_class-5/traces/per_class-5.json) ᵃ | [insufficient_evidence (low)](../agent-harness/exp/compact/r1/per_class-5/traces/per_class-5.json) ᵃ |
| per_class-6 | bruteforce (ftp) | **benign** | [benign (high)](../agent-harness/exp/baseline/r1/per_class-6/traces/per_class-6.json) | [benign (high)](../agent-harness/exp/compact/r1/per_class-6/traces/per_class-6.json) |
| per_class-7 | bruteforce (ssh) | **benign** | [probe (medium)](../agent-harness/exp/baseline/r1/per_class-7/traces/per_class-7.json) | [probe (medium)](../agent-harness/exp/compact/r1/per_class-7/traces/per_class-7.json) |
| per_class-8 | dos (udp) | dos | [dos (high)](../agent-harness/exp/baseline/r1/per_class-8/traces/per_class-8.json) | [probe (medium)](../agent-harness/exp/compact/r1/per_class-8/traces/per_class-8.json) |
| per_class-9 | dos (syn) | dos | [probe (high)](../agent-harness/exp/baseline/r1/per_class-9/traces/per_class-9.json) | [probe (medium)](../agent-harness/exp/compact/r1/per_class-9/traces/per_class-9.json) |
| per_class-10 | dos (udp) | **benign** | [probe (medium)](../agent-harness/exp/baseline/r1/per_class-10/traces/per_class-10.json) | [probe (medium)](../agent-harness/exp/compact/r1/per_class-10/traces/per_class-10.json) |
| per_class-11 | dos (slowloris) | **benign** | [benign (medium)](../agent-harness/exp/baseline/r1/per_class-11/traces/per_class-11.json) | not run ᵇ |
| per_class-12 | probe (os_fingerprinting) | probe | [probe (high)](../agent-harness/exp/baseline/r1/per_class-12/traces/per_class-12.json) | not run |
| per_class-13 | probe (portscan_udp) | probe | [probe (high)](../agent-harness/exp/baseline/r1/per_class-13/traces/per_class-13.json) | not run |
| per_class-14 | probe (portscan_tcp) | **benign** | [benign (high)](../agent-harness/exp/baseline/r1/per_class-14/traces/per_class-14.json) | not run |
| per_class-15 | probe (os_fingerprinting) | **benign** | [probe (medium)](../agent-harness/exp/baseline/r1/per_class-15/traces/per_class-15.json) | not run |

ᵃ incomplete: `token_budget_exhausted`, harness fallback.
ᵇ the recorded run failed with `llm_backend_error` before any LLM reply, so it is not a result.
Cases 11–15 were not run with the compact configuration because of the hosted model's usage limits.

**Discussion: baseline.** The baseline agent was run on the two benign flows and all twelve attack flows. Grouped by
what the detector did:

| Detector outcome | Cases | Baseline agent |
|---|---|---|
| benign flow, labelled benign | per_class-0, 1 | both kept benign: no false alarm |
| attack, correct class | per_class-4, 5, 8, 9, 12, 13 | class kept in 4, 8, 12, 13; per_class-9 moved to probe (still an alert); per_class-5 ended `insufficient_evidence` (token budget) |
| attack, missed as benign | per_class-6, 7, 10, 11, 14, 15 | per_class-7, 10 and 15 raised as attacks (all probe, correct for 15); per_class-6, 11 and 14 kept benign |

The agent adds most value where the detector is weakest. Of the six attacks the detector missed as benign, it raised
three as alerts (per_class-7, 10 and 15), and named the correct class in per_class-15. The class was not always
right, but an alert prompts investigation, while a benign label lets the attack pass unnoticed. It never turned a
detector alert into benign, and it kept both benign flows benign.

Over the twelve attack flows, the agent raised an alert in eight, where the detector raised six. It named the exact
class in five, where the detector named it in six. The agent still left three missed attacks as benign (per_class-6,
11 and 14, two of them with high confidence). It also moved one correctly detected DoS flow to probe (per_class-9),
and ran out of token budget on one bruteforce flow (per_class-5). On this small sample, the agent recovers alerts the
detector misses, at the cost of some class accuracy.

**Discussion: compact.** Both configurations were run with their own code on per_class-0, 1 and 4–10. They agreed on
seven of these nine cases, including the benign flows and the three missed attacks in this set (per_class-6 stayed benign;
per_class-7 and 10 were raised as probe). The compact agent was weaker on the two flows the detector got right where
the baseline also did: it ended per_class-4 as `insufficient_evidence` instead of bruteforce, and moved per_class-8
from dos to probe. It named the exact class in none of the seven attack flows, against two for the baseline. This is
consistent with the smaller tool results giving the agent less evidence to separate the attack classes.

**Cost per investigation** (mean over the nine cases run with both configurations: per_class-0, 1 and 4–10; from
each run's `result.json`):

| | Baseline | Compact |
|---|---|---|
| Tokens | 16,405 | 17,208 |
| LLM turns | 5.9 | 7.7 |
| Executed tool calls | 5.0 | 5.2 |
| Rejected tool calls | 0.0 | 1.7 |
| Wall time (s) | 182.0 | 153.1 |
| of which waiting for quota (s) | 175.3 | 145.3 |
| Total energy (J, CPU + RAM) | 1,832 | 1,543 |
| CPU energy (J) | 12.20 | 11.59 |
| CPU time of the process (s) | 3.11 | 2.95 |

The compact runs used about 16% less total energy, mostly because they spent less time waiting for quota. CPU energy
fell about 5%. Tokens rose about 5% and LLM turns by almost two per case. Every compact run first asked
`inspect_traffic` for `top_k` = 5, and seven of nine also asked `retrieve_security_knowledge` for `k` = 2. Both values
are outside the compact ranges (1–1), so the calls were rejected and each cost an extra turn. The ranges are not shown
in the prompt (Section 6).

### 9.3 Controlled experiments

Each case injects one fault or limit (from `cases.json`) into a flow the detector classifies correctly with confidence
≥ 0.8. All three flows are benign.

| Case | Injected condition | What happened (from the trace) | Status |
|---|---|---|---|
| [tool_failure_transient-0](../agent-harness/demo/tool_failure_transient-0/traces/tool_failure_transient-0.json) | `explain_prediction` fails on its first call only | The agent saw the error and retried; the retry succeeded. It then made more explain and retrieval calls until the harness token budget (24,000) ran out, so the run ended with the harness fallback `insufficient_evidence`. | incomplete, `token_budget_exhausted` |
| [tool_failure_permanent-0](../agent-harness/demo/tool_failure_permanent-0/traces/tool_failure_permanent-0.json) | `explain_prediction` fails on every call | The tool was disabled after two failures, and both failures are recorded. The agent finished with its own answer, benign (medium), and listed the missing explanation as a limitation. | incomplete, `required_tool_unavailable:explain_prediction` |
| [budget-0](../agent-harness/demo/budget-0/traces/budget-0.json) | `max_tool_calls` = 2 | After two tool calls the agent's early final answer was rejected. Its next tool request was refused with `TOOL_BUDGET_EXHAUSTED`. It then answered benign (medium) with the evidence it had. | incomplete, `tool_call_budget_exhausted` |

In every case the harness handled the fault deterministically, recorded it in the trace and ended the run cleanly. All
27 recorded traces pass `verify_trace.py`.

---

## 10. Reading a run: `result.json` and the trace file

Every run writes two files into its `--out_dir`:

```
<out_dir>/
    result.json                 outcome, metrics, energy, resources, validation result (one per run)
    traces/<case_id>.json       the full trace: prompt, every model turn, every tool call and result, evidence
```

Example: [`agent-harness/exp/baseline/r1/per_class-7/`](../agent-harness/exp/baseline/r1/per_class-7). Run the
commands below from `agent-harness/`.

### 10.1 `result.json`

| Field | Meaning |
|---|---|
| `case_id`, `row_id`, `scenario` | which flow was investigated |
| `status`, `incomplete_reason` | `completed` or `incomplete`, and why |
| `generated_by` | `agent` or `harness_fallback` |
| `missing_required_tools` | required tools with no successful executed call |
| `assessment` | `verdict`, `confidence`, `summary`, `evidence` (each with `evidence_id`, `call_id`, `finding`), `conflicts`, `limitations`, `recommended_action` |
| `metrics` | `llm_calls`, `tool_calls`, `tool_failures`, `cache_hits`, `invalid_actions`, `final_rejections`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `wall_seconds`, `wait_seconds`, `llm_seconds`, `tool_seconds` |
| `truth`, `correct` | ground truth and whether the verdict matches (evaluation only; `correct` is `null` for `insufficient_evidence`) |
| `trace_path`, `trace_valid`, `trace_failed_checks` | where the trace is and whether it passed validation |
| `energy` | `setup` and `investigation`: `energy_j`, `cpu_energy_j`, `ram_energy_j`, `duration_s`, mean powers; `method` describes the measurement |
| `resources` | CPU time and peak memory for `setup` and `investigation` |

```bash
R=exp/baseline/r1/per_class-7/result.json

# outcome
python -c "import json; r=json.load(open('$R')); a=r['assessment']; print(r['status'], r['incomplete_reason'], '|', a['verdict'], a['confidence'], '| truth', r['truth'], 'correct', r['correct'])"

# the final assessment with its citations
python -c "import json; print(json.dumps(json.load(open('$R'))['assessment'], indent=1))"

# metrics, energy and resources
python -c "import json; r=json.load(open('$R')); print(json.dumps(r['metrics'], indent=1)); print(json.dumps(r['energy']['investigation'], indent=1)); print(json.dumps(r['resources']['investigation'], indent=1))"
```

### 10.2 The trace file

| Field | Meaning |
|---|---|
| `schema_version` | `trace-v2` |
| `investigation_id`, `started_at`, `finished_at` | run identity and timing (UTC) |
| `case` | `case_id`, `scenario`, `row_id` (and any `faults` / `budget`); ground truth is removed |
| `config` | `budget`, `required_tools`, `faults`, `backend` (model, temperature, seed, limits), `toolbox` (`model_id`, classes, pool size, thresholds), `prompt_version`, `code_sha256` of `agent_harness.py` and `agent_tools.py` |
| `system_prompt` | the exact prompt sent (Section 6) |
| `steps` | the timeline in order: `llm` (raw reply, tokens, seconds), `tool` (call ID, status, evidence IDs), `harness` events (`invalid_output`, `final_rejected`) and `llm_error`; `t` is seconds since start |
| `calls` | one record per tool call: `call_id`, `tool`, `args` (normalised), `status` (`success` / `failed` / `rejected` / `cached`), `error_type`, `error`, `result`, `result_sha256`, `evidence_ids`, timings |
| `evidence` | every evidence item: `evidence_id`, `call_id`, `tool`, `kind`, `path`, `summary` |
| `result` | the same outcome block as in `result.json` |

```bash
T=exp/baseline/r1/per_class-7/traces/per_class-7.json

# timeline: model turns and tool calls
python -c "
import json; t=json.load(open('$T'))
for s in t['steps']:
    if s['type']=='llm':  print(f\"{s['t']:>8}s  LLM   {s['prompt_tokens']}+{s['completion_tokens']} tok  {s['raw'][:110]}\")
    elif s['type']=='tool': print(f\"{s['t']:>8}s  TOOL  {s['call_id']} {s['tool']} {s['status']} {s.get('evidence_ids', s.get('error',''))}\")
    else: print(f\"{s['t']:>8}s  {s['type'].upper()}  {s.get('event','')} {s.get('detail', s.get('error',''))}\")"

# every tool call with its arguments and evidence IDs
python -c "
import json; t=json.load(open('$T'))
for c in t['calls']: print(c['call_id'], c['tool'], c['status'], c['args'], c['evidence_ids'], c['error'] or '')"

# all evidence items the agent could cite
python -c "
import json; t=json.load(open('$T'))
for e in t['evidence']: print(e['evidence_id'], e['kind'], repr(e['path']), '-', e['summary'])"

# resolve one cited evidence ID to the exact stored data
python -c "
import json, sys; sys.path.insert(0, '.'); from agent_tools import resolve_pointer
t=json.load(open('$T')); eid='c2.E4'
e=next(x for x in t['evidence'] if x['evidence_id']==eid); c=next(x for x in t['calls'] if x['call_id']==e['call_id'])
print(json.dumps(resolve_pointer(c['result'], e['path']), indent=1))"

# the prompt that was sent
python -c "import json; print(json.load(open('$T'))['system_prompt'])"
```

### 10.3 Verify a trace

```bash
# structural checks only (no detector needed)
python verify_trace.py exp/baseline/r1/per_class-7/traces/per_class-7.json

# plus a claim-vs-evidence review sheet to tick by hand
python verify_trace.py exp/baseline/r1/per_class-7/traces/per_class-7.json --review review.md

# plus re-execution of every tool call (needs detector.joblib in --art_dir, Section 11.3)
python verify_trace.py --run_dir exp/baseline/r1/per_class-7 --case per_class-7 \
  --art_dir ../netslabs/artifacts_demo --split test --reexecute --json validation.json
```

`--run_dir` reads `<run_dir>/traces/*.json`, so point it at a single run folder. A passing check proves traceability,
not that the model's wording is correct. Open `review.md` and compare each claim with the evidence printed under it.

---

## 11. Reproduce

### 11.1 Setup

```bash
git clone https://github.com/Dineth-Udugamasooriya/nw-intrusion-detection.git
cd nw-intrusion-detection
pip install -r requirements.txt
```

Create `agent-harness/.env` with your Groq key (it is loaded automatically and is listed in `.gitignore`). The compact
folder needs its own copy:

```dotenv
GROQ_API_KEY=<your-key>
```

```bash
cp agent-harness/.env agent-harness-compact/.env
```

### 11.2 Dataset

From `netslabs/`, with KaggleHub (set `KAGGLEHUB_CACHE` to choose where it is stored):

```bash
cd netslabs
KAGGLEHUB_CACHE=./kagglehub_cache python download_data.py
```

The file used in this project is
`./kagglehub_cache/datasets/netslabdemo/netslab-5g-oran-idd/versions/4/Network_Dataset.csv`. You can also download it
from https://www.kaggle.com/datasets/netslabdemo/netslab-5g-oran-idd.

### 11.3 Train the detector

Run from `netslabs/`. The stratified model goes into `artifacts_demo/`, the folder every recorded agent run uses
(its `cases.json` is kept).

```bash
DATA=./kagglehub_cache/datasets/netslabdemo/netslab-5g-oran-idd/versions/4/Network_Dataset.csv

# stratified split (used by the agent)
python random_forrest_v1.py --file "$DATA" --label_col attack_category --benign_label benign \
  --attack_labels dos probe bruteforce --max_per_class 100000 --seed 42 --out_dir artifacts_demo

# attack-type holdout (evaluation of unseen attack types only)
python random_forrest_v1.py --file "$DATA" --label_col attack_category --benign_label benign \
  --attack_labels dos probe bruteforce --max_per_class 100000 --seed 42 \
  --split holdout_type --holdout_types slowloris portscan_udp ftp --out_dir artifacts_demo_holdout
```

### 11.4 Cases

`netslabs/artifacts_demo/cases.json` is already in the repository. Only regenerate it after retraining on different
data, because the case IDs in Section 9 refer to this file. Regenerating also replaces the hand-picked `per_class-14`
and `per_class-15` (Section 9.2):

```bash
cd ../agent-harness
python run_investigation.py --art_dir ../netslabs/artifacts_demo --list
# python make_cases.py --art_dir ../netslabs/artifacts_demo --n 4 --seed 0     # regenerate (overwrites cases.json)
```

### 11.5 Run an investigation (Groq)

From `agent-harness/`. Always pass `--backend openai` or `--backend replay`: the default value, `rule`, has no
backend in this version of `agent_harness.py`.

```bash
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test --case_id per_class-0 \
  --backend openai --provider Groq --model qwen/qwen3.8-27b --extra_body '{"reasoning_effort":"none"}' \
  --temperature 0 --seed 0 --max_tokens 1200 --max_seconds 600 --tpm_limit 7000 --rpm_limit 9 \
  --energy --verify_reexecute --out_dir exp/baseline/r1/per_class-0
```

- **Compact:** run the same command from `agent-harness-compact/`, with
  `--out_dir ../agent-harness/exp/compact/r1/per_class-0`.
- **Controlled experiments:** use `--case_id tool_failure_transient-0`, `tool_failure_permanent-0`, `invalid_input-0`
  or `budget-0`. The fault or budget comes from the case.
- **Other ways to choose a flow:** `--scenario per_class --index 6`, or `--row_id 28123` for any flow in the pool.

### 11.6 Replay a recorded run (no API calls)

Replays the recorded model replies. The tools, SHAP, retrieval, budgets, evidence IDs, hashes and validation all run
live again. It needs the same detector that made the recording.

```bash
python run_investigation.py --art_dir ../netslabs/artifacts_demo --split test --case_id per_class-7 \
  --backend replay --replay_dir exp/baseline/r1/per_class-7/traces --out_dir runs/replay/per_class-7
```

If the code or detector changed since the recording, it stops with
`replay exhausted: this run diverged from the recorded trace`.

---

## 12. Conclusion and limitations

The Random Forest detector performs well on known traffic: test macro-F1 0.904, near-perfect DoS and probe detection,
and most errors between benign and bruteforce. On attack types it never saw in training, macro-F1 falls to 0.524. The
agent harness complements the detector where it is weakest. Of six attacks the detector missed as benign, the baseline
agent raised three as alerts. It never turned a detector alert into benign and raised no false alarm on the benign
flows. The compact configuration cost about 16% less energy but gave less precise verdicts. Every answer is traceable
to stored, hashed tool results.

**Limitations**

- **Usage limits:** the hosted model's limits (about 7,000 tokens and 9 requests per minute, and a daily token quota)
  pushed the design toward the compact configuration. The same limits meant not every case was run with both
  configurations, and each run spent most of its time waiting for quota.
- **Knowledge base:** 16 short hand-written summaries of public guidance. A richer base (attack signatures, protocol
  documentation, historical incident data) would give the agent more evidence to reason with.
- **Energy:** modelled process-level CPU and RAM energy only. LLM inference is outside the boundary.
- **Sample size:** 14 baseline and 9 compact cases, one run each; two of the cases were picked by hand.

---

## References

1. S. B. Khalifa, R. Taheri and Z. Pooranian, "Lightweight Intrusion Detection Baselines for Open RAN xApps," 2026 IEEE
   International Conference on Communications Workshops (ICC Workshops), Glasgow, United Kingdom, 2026, pp. 1-6,
   doi: 10.1109/ICCWorkshops63917.2026.11586479.
2. MITRE ATT&CK. T1046 Network Service Discovery. https://attack.mitre.org/techniques/T1046/
3. MITRE ATT&CK. T1499 Endpoint Denial of Service. https://attack.mitre.org/techniques/T1499/
4. MITRE ATT&CK. T1498 Network Denial of Service. https://attack.mitre.org/techniques/T1498/
5. MITRE ATT&CK. T1110 Brute Force. https://attack.mitre.org/techniques/T1110/
6. Yao et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023. arXiv:2210.03629.
7. Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 2020. arXiv:2005.11401.
8. Lundberg, Lee. A Unified Approach to Interpreting Model Predictions. NeurIPS 30, 2017, pp. 4765-4774.
   arXiv:1705.07874.
9. Lundberg et al. From local explanations to global understanding with explainable AI for trees. Nature Machine
   Intelligence 2, 2020. arXiv:1905.04610.
10. CodeCarbon. https://docs.codecarbon.io/latest/

## Appendix: experiment conditions

- **Agent model:** `qwen/qwen3.8-27b` on Groq, temperature 0, seed 0, `reasoning_effort` none, max reply 1,200 tokens.
- **Client-side provider limits:** 7,000 tokens/min and 9 requests/min. Investigation time limit 600 s.
- **Detector:** model id `rf-1c0c033097`, evaluation pool of 63,065 test flows.
- **Local machine:** Intel Core i9-13900K (32 threads), 31 GiB RAM. An RTX 3090 Ti is present but not used by the
  agent. The machine was shared with other active users.