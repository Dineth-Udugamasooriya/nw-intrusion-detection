"""
Agent harness: registers tools, keeps investigation state, enforces budgets, validates every
model output, retains failed calls, and records a full trace (timings + token counts).

Protocol: each turn the LLM returns ONE JSON object
   {"thought": ..., "action": "tool",  "tool": <name>, "args": {...}}
   {"thought": ..., "action": "final", "assessment": {...}}
The model chooses tool order, arguments and follow-ups; the harness only validates and executes.
"""
import hashlib, json, os, re, time, uuid
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from agent_tools import ToolError, result_hash
import requests

# version identifiers
PROMPT_VERSION = "v2"
TRACE_SCHEMA = "trace-v2"

_HERE = os.path.dirname(os.path.abspath(__file__))


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# To record the code version used for a run, hash the source of the harness and tools.
def _code_hashes():
    out = {}
    for f in ("agent_harness.py", "agent_tools.py"):
        try:
            out[f] = hashlib.sha256(open(os.path.join(_HERE, f), "rb").read()).hexdigest()[:16]
        except OSError:
            pass
    return out


# ============================================================================ budgets
@dataclass
class Budget:
    max_tool_calls: int = 10          # executed tool calls (cache hits / invalid calls not counted)
    max_llm_calls: int = 14           # LLM turns
    max_total_tokens: int = 24000     # prompt + completion tokens summed over all LLM calls
    max_seconds: float = 180.0        # wall-clock for the whole investigation
    max_failures_per_tool: int = 2    # after this many failed executions a tool is disabled
    max_invalid_actions: int = 3      # unparsable outputs + invalid/unknown tool calls
    max_final_rejections: int = 2     # times a premature / malformed final answer is sent back
    max_result_chars: int = 3500      # tool result characters shown to the model


# ============================================================================ LLM backends (Base class)
# Both OpenAI-compatible and Replay backends implement the same chat() interface, returning a dict with
#   text, prompt_tokens, completion_tokens, meta
class LLMBackend:
    name = "base"
    max_tokens = 700

    def chat(self, messages, state=None):
        raise NotImplementedError

    def describe(self):
        return {"backend": self.name}


# estimates the number of tokens based on text length (roughly 4 chars per token)
def _est_tokens(msgs_or_text):
    if isinstance(msgs_or_text, str):
        return max(1, len(msgs_or_text) // 4)
    return max(1, sum(len(m["content"]) for m in msgs_or_text) // 4)


class OpenAICompatBackend(LLMBackend):
    """Client for a hosted OpenAI-compatible chat API serving an OPEN-WEIGHTS model (e.g. Groq). The API key
    is read from an environment variable and is never written to traces. Client-side quota control
    (tpm_limit / rpm_limit) keeps requests inside the provider's per-minute limits; waiting time is reported
    separately in the trace metadata."""
    name = "openai_compatible"

    def __init__(self, base_url, model, temperature=0.0, max_tokens=700, seed=0, timeout=300, json_mode=False,
                 api_key_env=None, send_seed=True, min_interval=0.0, max_retries=5, provider="", extra_body=None,
                 tpm_limit=0, rpm_limit=0, quota_window_s=60.0, max_wait_s=120.0):
        self.base_url, self.model, self.temperature = base_url.rstrip("/"), model, temperature
        self.max_tokens, self.seed, self.timeout, self.json_mode = max_tokens, seed, timeout, json_mode
        self.send_seed, self.min_interval, self.max_retries, self.provider = send_seed, min_interval, max_retries, provider
        self.api_key_env, self.extra_body = api_key_env, dict(extra_body or {})
        self.tpm_limit, self.rpm_limit, self.quota_window_s, self.max_wait_s = tpm_limit, rpm_limit, quota_window_s, max_wait_s
        
        self.api_key = os.environ.get(api_key_env) if api_key_env else None
        if api_key_env and not self.api_key:
            raise RuntimeError(f"environment variable {api_key_env} is not set")

        self._last, self._events = 0.0, []     # _events: [timestamp, tokens] of recent successful requests

    # This method controls how frequently the backend sends API requests (Client side rate limitter)
    # 1. Removes events outside the quota window.
    # 2. Adds up recent token usage.
    # 3. Counts recent requests.
    # 4. Checks whether the next request would exceed either limit.
    # 5. Sleeps until enough quota becomes available.
    def _wait_for_quota(self, est):
        if self.tpm_limit and est > self.tpm_limit:
            raise RuntimeError(f"estimated request size {est} tokens exceeds the TPM limit {self.tpm_limit}; "
                               "shorten the prompt or lower --max_tokens")
        waited = 0.0
        while True:
            now = time.time()
            self._events = [e for e in self._events if now - e[0] < self.quota_window_s]
            used = sum(e[1] for e in self._events)
            if not (
                (self.tpm_limit and used + est > self.tpm_limit) 
                or
                (self.rpm_limit and len(self._events) >= self.rpm_limit)
                ):
                return waited

            wait = max(self.quota_window_s - (now - self._events[0][0]) + 0.2, 0.2)
            time.sleep(wait) # sleep until enough quota becomes available (plus a small buffer)
            waited += wait

    def chat(self, messages, state=None):
        
        # request body
        payload = {
            "model": self.model, 
            "messages": messages, 
            "temperature": self.temperature,
            "max_tokens": self.max_tokens
            }

        if self.send_seed:
            payload["seed"] = self.seed
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.extra_body)   # provider-specific fields, e.g. reasoning controls

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        est = sum(len(m["content"]) for m in messages) // 3 + self.max_tokens // 2 # rough estimate of tokens for quota control

        waited, retries = 0.0, 0

        for attempt in range(self.max_retries + 1):
            waited += self._wait_for_quota(est)

            gap = self.min_interval - (time.time() - self._last) # ensure minimum interval between requests

            if gap > 0:
                time.sleep(gap) # sleep to enforce minimum interval between requests
                waited += gap

            self._last = time.time()

            r = requests.post(
                f"{self.base_url}/chat/completions", 
                json=payload, 
                headers=headers, 
                timeout=self.timeout
                )

            # retry
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                ra = r.headers.get("retry-after", "") # this header provide the wait time

                delay = float(ra) if re.fullmatch(r"\d+(\.\d+)?", ra) else min(2 ** attempt * 2, 60) # use the header if available, otherwise exponential backoff

                if delay > self.max_wait_s:
                    raise RuntimeError(f"HTTP {r.status_code}: provider asks to wait {delay:.0f}s (daily quota reached?)")
                time.sleep(delay)
                waited += delay
                retries += 1
                continue

            r.raise_for_status()
            break

        j = r.json()
        text = j["choices"][0]["message"].get("content") or ""

        # record token usage for quota control
        u = j.get("usage") or {}
        pt = u.get("prompt_tokens") or _est_tokens(messages)
        ct = u.get("completion_tokens") or _est_tokens(text)

        self._events.append([time.time(), pt + ct])
        
        return {
            "text": text, 
            "prompt_tokens": pt, 
            "completion_tokens": ct,
            "meta": {
                "served_model": j.get("model"), 
                "system_fingerprint": j.get("system_fingerprint"),
                "http_retries": retries, 
                "wait_s": round(waited, 3)
                }
            }

    def describe(self):
        return {"backend": self.name, "provider": self.provider or "unspecified", "base_url": self.base_url,
                "model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "seed": self.seed if self.send_seed else None, "json_mode": self.json_mode,
                "min_interval_s": self.min_interval, "max_retries": self.max_retries, "extra_body": self.extra_body,
                "tpm_limit": self.tpm_limit, "rpm_limit": self.rpm_limit}


class ReplayBackend(LLMBackend):
    """Replays the recorded LLM outputs of an earlier run. Tools, budgets, validation and scoring are
    re-executed live."""

    name = "replay"
    max_tokens = 0

    def __init__(self, trace_dir):
        self.trace_dir, self._steps, self._pos, self.recorded_from = trace_dir, {}, {}, None

    def chat(self, messages, state=None):
        cid = state["case"]["case_id"] # identifies the investigation currently being replayed

        # Load the recorded trace for this case if not already loaded. Extract only the LLM steps (type="llm") and store them in self._steps[cid].
        if cid not in self._steps:
            t = json.load(
                open(os.path.join(self.trace_dir, f"{cid}.json"))
            )
            self._steps[cid] = [
                s for s in t["steps"] if s["type"] == "llm"
            ]
            self.recorded_from = self.recorded_from or t["config"]["backend"]

        i = self._pos.get(cid, 0)
        if i >= len(self._steps[cid]):
            raise RuntimeError("replay exhausted: this run diverged from the recorded trace")

        self._pos[cid] = i + 1
        s = self._steps[cid][i]

        return {
            "text": s["raw"], 
            "prompt_tokens": s["prompt_tokens"], 
            "completion_tokens": s["completion_tokens"]
            }

    def describe(self):
        return {"backend": self.name, "trace_dir": self.trace_dir, "recorded_from": self.recorded_from}


# ============================================================================ prompt
SYSTEM_TEMPLATE = """You are a network-security investigation agent supporting a 5G O-RAN security analyst.
OBJECTIVE: An intrusion-detection alert was raised on one network flow. Decide whether the flow is benign or an intrusion and, if an intrusion, which attack family it belongs to (classes: __CLASSES__). Justify the decision only with evidence returned by your tools.

TOOLS (one call per turn):
__TOOLS__

HOW TO WORK
- You choose the tool order, the arguments and any follow-up calls, using what earlier results showed.
- A standard investigation needs at least one successful call to every tool above; do not give a final answer before that.
- Evidence can be incomplete or conflicting (for example low_confidence from the detector, or detector class not matching traffic statistics or security guidance). In that case make additional, purposeful calls (for example explain the runner-up class with target_class, or search guidance for the competing hypothesis). If the conflict remains unresolved, use verdict "insufficient_evidence" instead of guessing.
- The detector was trained on a limited set of attack variants and can be wrong on unseen ones.
- If a tool result has ok=false, read the error, fix the arguments and retry, or continue without that tool. Never invent tool results.
- Limits: at most __MAXTOOLS__ tool calls and __MAXTURNS__ turns.

OUTPUT: reply with exactly ONE JSON object and nothing else.
Tool call: {"thought": "<=40 words", "action": "tool", "tool": "<tool name>", "args": {...}}
Final answer: {"thought": "...", "action": "final", "assessment": {"verdict": "<__CLASSES__|insufficient_evidence>", "confidence": "low|medium|high", "summary": "<=80 words", "evidence": [{"evidence_id": "c2.E3", "finding": "specific observation restated from that evidence item"}], "conflicts": ["..."], "limitations": ["..."], "recommended_action": "..."}}
Every evidence item must cite an evidence_id that appears in the "evidence" list of a TOOL_RESULT you received, and its finding must restate values that are in that returned result. Do not cite anything you did not receive."""


# populate placeholders in the system prompt with the toolbox classes and tools, and the budget limits
def build_system_prompt(toolbox, budget):
    tools = []
    for name, s in toolbox.specs.items():
        args = {k: {kk: vv for kk, vv in v.items() if kk in ("type", "enum", "default", "description")}
                for k, v in s["schema"]["properties"].items()}
        tools.append(json.dumps({"name": name, "description": s["description"], "args": args,
                                 "required": s["schema"]["required"]}))
                                 
    return (SYSTEM_TEMPLATE
            .replace("__CLASSES__", "|".join(toolbox.classes))
            .replace("__TOOLS__", "\n".join(tools))
            .replace("__MAXTOOLS__", str(budget.max_tool_calls))
            .replace("__MAXTURNS__", str(budget.max_llm_calls))
            )


# ============================================================================ parsing / validation
# extract a JSON object from the LLM's response.
def extract_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object found")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1]) # extracted text is conerted to a python dict
    raise ValueError("unterminated JSON object")


# harness identifies the action type and validates the fields. Returns ("tool", (name, args)) or ("final", assessment).
def parse_action(obj):
    if not isinstance(obj, dict):
        raise ValueError("output must be a JSON object")

    act = obj.get("action")

    if act in ("tool", "call_tool", "call") or (act is None and "tool" in obj):
        if not isinstance(obj.get("tool"), str):
            raise ValueError("'tool' must be a tool name string")
        return "tool", (obj["tool"], obj.get("args", {}))

    if act in ("final", "finish") or (act is None and ("assessment" in obj or "verdict" in obj)):
        return "final", obj.get("assessment", obj)

    raise ValueError("'action' must be 'tool' or 'final'")


def _strs(x, n=5, m=300):
    return [str(i)[:m] for i in x[:n]] if isinstance(x, list) else []


def validate_assessment(a, evidence, classes):
    """evidence: registry {evidence_id: record} of observations returned by SUCCESSFUL tool calls."""
    if not isinstance(a, dict):
        return ["assessment must be a JSON object"], None

    errs, verdicts = [], list(classes) + ["insufficient_evidence"]

    if a.get("verdict") not in verdicts:
        errs.append(f"verdict must be one of {verdicts}")

    if a.get("confidence") not in ("low", "medium", "high"):
        errs.append("confidence must be low, medium or high")

    if not isinstance(a.get("summary"), str) or not a["summary"].strip():
        errs.append("summary must be a non-empty string")

    ev = a.get("evidence")
    if not isinstance(ev, list):
        errs.append("evidence must be a list")
        ev = []
    clean_ev = []
    for e in ev:
        if not isinstance(e, dict) or not isinstance(e.get("finding"), str) or not e["finding"].strip():
            errs.append("each evidence item needs evidence_id and finding")
        elif e.get("evidence_id") not in evidence:
            errs.append(f"evidence_id {e.get('evidence_id')!r} was never returned by a successful tool call "
                        f"(valid ids: {sorted(evidence)})")
        else:
            clean_ev.append({"evidence_id": e["evidence_id"], "call_id": evidence[e["evidence_id"]]["call_id"],
                             "finding": e["finding"].strip()[:400]})
    if not errs and a["verdict"] in classes and not clean_ev:
        errs.append("a verdict other than insufficient_evidence needs at least one grounded evidence item")
    if errs:
        return errs, None
    return [], {"verdict": a["verdict"], "confidence": a["confidence"], "summary": a["summary"].strip()[:600],
                "evidence": clean_ev, "conflicts": _strs(a.get("conflicts")), "limitations": _strs(a.get("limitations")),
                "recommended_action": str(a.get("recommended_action", ""))[:300]}


# ============================================================================ investigator
class Investigator:
    def __init__(self, toolbox, backend, budget=None, required_tools=None, faults=None, trace_dir="traces"):
        self.tb, self.backend = toolbox, backend
        self.budget = budget or Budget()

        self.required = list(required_tools or toolbox.tool_names)
        self.faults0, self.trace_dir = dict(faults or {}), trace_dir
        self.system_prompt = build_system_prompt(toolbox, self.budget)

    # to check whether the investigation can continue, returns None if ok or a string reason if the budget is exhausted
    def _budget_reason(self, M, t0, msgs):
        B = self.budget
        if time.time() - t0 > B.max_seconds:
            return "time_budget_exhausted"
        if M["llm_calls"] >= B.max_llm_calls:
            return "llm_call_budget_exhausted"
        if M["prompt_tokens"] + M["completion_tokens"] + _est_tokens(msgs) + self.backend.max_tokens > B.max_total_tokens:
            return "token_budget_exhausted"
        return None

    def run(self, case):
        B, t0 = self.budget, time.time()
        print(f"[agent] investigating {case['case_id']} with {self.backend.describe()}", flush=True)

        inv_id = uuid.uuid4().hex[:12] # inv_id is a unique identifier for this investigation run
        started_at = _now()

        faults = dict(self.faults0)
        calls, steps, evidence = [], [], {}

        state = {"case": case, "calls": calls, "unavailable": set(), "evidence": evidence}

        #Initialize the conversation (user + system prompt)
        msgs = [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"ALERT {case['case_id']}: an intrusion-detection alert was raised for the "
                 f"network flow with row_id={case['row_id']}. Investigate it and produce the final assessment."}]
        
        # Initialize metrics and flags for the investigation run
        M = dict(llm_calls=0, tool_calls=0, tool_failures=0, cache_hits=0, invalid_actions=0, final_rejections=0,
                 prompt_tokens=0, completion_tokens=0, llm_seconds=0.0, tool_seconds=0.0, wait_seconds=0.0)
        fails, must_finalize, reason, final = {}, False, None, None

        # add a log entry with the elapsed time since the start of the investigation
        def log(**kw):
            kw["t"] = round(time.time() - t0, 3)
            steps.append(kw)

        # feed a tool result back to the LLM, truncating if necessary and including remaining budget
        def feed(obj):
            s = json.dumps(obj, separators=(",", ":"), default=str)
            if len(s) > B.max_result_chars:
                s = s[:B.max_result_chars] + "...[truncated]"

            left = {
                "tool_calls_left": B.max_tool_calls - M["tool_calls"], 
                "turns_left": B.max_llm_calls - M["llm_calls"]
                }

            msgs.append({
                "role": "user", 
                "content": f"TOOL_RESULT {s}\nBUDGET {json.dumps(left)}"
                })

        def ev_list(call):
            return [
                {
                    "id": e, 
                    "kind": evidence[e]["kind"], 
                    "summary": evidence[e]["summary"]
                } 
                for e in call["evidence_ids"]
                ]

        # finalizes a tool call record, logs it, and feeds the result back to the LLM if necessary
        def close(call, status, error_type=None, error=None):
            call["status"], call["ended_at"] = status, _now()
            if error_type:
                call["error_type"], call["error"] = error_type, error
            if status != "success" and status != "cached":
                log(type="tool", call_id=call["call_id"], tool=call["tool"], ok=False, status=status,
                    error_type=call["error_type"], error=call["error"])

        def reject(call, error_type, error):
            close(call, "rejected", error_type, error)
            feed({"call_id": call["call_id"], "tool": call["tool"], "ok": False, "error_type": error_type, "error": error})

        while final is None:
            reason = self._budget_reason(M, t0, msgs)
            if reason:
                print(f"[agent] stopping: {reason}", flush=True)
                break
            ts = time.time()
            print(f"[agent] requesting model response ({M['llm_calls'] + 1}/{B.max_llm_calls})", flush=True)

            try:
                out = self.backend.chat(msgs, state)
            except Exception as e:
                print(f"[agent] model request failed: {type(e).__name__}: {e}", flush=True)
                log(type="llm_error", error=f"{type(e).__name__}: {e}")
                reason = "llm_backend_error"
                break

            dt = time.time() - ts
            M["llm_calls"] += 1
            M["llm_seconds"] += dt
            M["prompt_tokens"] += out["prompt_tokens"]
            M["completion_tokens"] += out["completion_tokens"]
            text = out["text"]
            msgs.append({"role": "assistant", "content": re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip() or text})

            M["wait_seconds"] += float((out.get("meta") or {}).get("wait_s", 0.0))   # throttle/retry waiting

            print(f"[agent] received response in {dt:.1f}s "
                  f"({out['prompt_tokens']} prompt + {out['completion_tokens']} completion tokens)", flush=True)
            log(type="llm", seconds=round(dt, 3), prompt_tokens=out["prompt_tokens"],
                completion_tokens=out["completion_tokens"], raw=text[:8000], meta=out.get("meta"))
            try:
                kind, payload = parse_action(extract_json(text))
            except Exception as e:
                M["invalid_actions"] += 1
                print(f"[agent] invalid model response: {e}", flush=True)
                log(type="harness", event="invalid_output", detail=str(e))
                if M["invalid_actions"] > B.max_invalid_actions:
                    reason = "too_many_invalid_actions"
                    break
                msgs.append({"role": "user", "content": f"INVALID_OUTPUT ({e}). Reply with exactly one JSON object as specified."})
                continue

            if kind == "tool":
                name, args = payload
                print(f"[agent] requested tool: {name}", flush=True)
                if must_finalize:
                    reason = "tool_call_budget_exhausted"
                    break

                call = {"call_id": f"c{len(calls) + 1}", "investigation_id": inv_id, "tool": name, "args": args,
                        "status": "pending", "ok": False, "executed": False, "cached": False, "cached_from": None,
                        "started_at": _now(), "ended_at": None, "duration_s": 0.0, "error_type": None, "error": None,
                        "result": None, "result_sha256": None, "evidence_ids": []}
                calls.append(call)

                try:
                    call["args"] = norm = self.tb.validate(name, args)
                except ToolError as e:
                    M["invalid_actions"] += 1
                    print(f"[agent] rejected tool {name}: {e}", flush=True)
                    reject(call, "invalid_arguments" if name in self.tb.tool_names else "unknown_tool", str(e))
                    if M["invalid_actions"] > B.max_invalid_actions:
                        reason = "too_many_invalid_actions"
                        break
                    continue

                if name in state["unavailable"]:
                    reject(call, "tool_disabled", "tool disabled after repeated failures; do not call it again")
                    continue

                # Caching mechanism
                # Caching identical successful calls (same tool, same args) to avoid re-executing them. If a prior identical call was successful, reuse its result.
                prior = next((c for c in calls[:-1] if c["ok"] and c["executed"] and c["tool"] == name and c["args"] == norm), None) # Cache key: (tool name, normalized args)

                if prior is not None:   # identical successful call already executed: reuse it and record the origin
                    call.update(ok=True, cached=True, cached_from=prior["call_id"], result=prior["result"],
                                result_sha256=prior["result_sha256"], evidence_ids=list(prior["evidence_ids"]))
                    close(call, "cached")
                    M["cache_hits"] += 1
                    print(f"[agent] using cached result for {name} ({prior['call_id']})", flush=True)
                    log(type="tool", call_id=call["call_id"], tool=name, ok=True, status="cached", cached_from=prior["call_id"], args=norm)
                    feed({"call_id": call["call_id"], "tool": name, "ok": True, "cached_from": prior["call_id"],
                          "note": "identical to an earlier call; result unchanged", "evidence": ev_list(call)})
                    continue

                # Enforce tool call budget: if the number of executed tool calls exceeds the maximum allowed, finalize the investigation and prompt the model to give a final answer with the evidence collected so far.    
                if M["tool_calls"] >= B.max_tool_calls:
                    must_finalize = True
                    close(call, "rejected", "tool_call_budget_exhausted", "no tool calls left")
                    msgs.append({"role": "user", "content": "TOOL_BUDGET_EXHAUSTED: no tool calls left. Give your final answer now with the evidence you have (use insufficient_evidence if it is not enough)."})
                    continue

                M["tool_calls"] += 1
                call["executed"] = True
                ts = time.time()
                call["started_at"] = _now()
                print(f"[agent] running {name} ({M['tool_calls']}/{B.max_tool_calls})", flush=True)

                try:
                    if faults.get(name, 0) > 0:
                        faults[name] -= 1
                        raise RuntimeError("simulated tool failure (fault injection)")

                    result = self.tb.execute(name, norm) # execute the tool with the validated arguments

                    # Create the evidence IDs from the tool result and store them in the evidence registry. 
                    idx = self.tb.evidence_index(name, result) 

                    # call["result"], call["result_sha256"], call["ok"] = result, result_hash(result), True
                    call["result"] = result
                    call["result_sha256"] = result_hash(result)
                    call["ok"] = True
                    
                    # generate evidence IDs
                    for n, e in enumerate(idx, 1):
                        eid = f"{call['call_id']}.E{n}"
                        
                        evidence[eid] = {
                            "evidence_id": eid,
                            "call_id": call["call_id"],
                            "tool": name,
                            "kind": e["kind"],
                            "path": e["path"],
                            "summary": e["summary"]
                            }

                        call["evidence_ids"].append(eid)

                except ToolError as e:
                    call["error_type"], call["error"] = "tool_error", str(e)
                except Exception as e:
                    call["error_type"], call["error"] = "tool_failure", f"{type(e).__name__}: {e}"

                # Update the tool execution time
                call["duration_s"] = round(time.time() - ts, 4)
                M["tool_seconds"] += call["duration_s"]

                if call["ok"]:
                    close(call, "success")
                    print(f"[agent] {name} completed in {call['duration_s']:.2f}s "
                          f"(evidence: {len(call['evidence_ids'])})", flush=True)
                    log(type="tool", call_id=call["call_id"], tool=name, ok=True, status="success", args=norm,
                        seconds=call["duration_s"], evidence_ids=call["evidence_ids"])
                    feed({"call_id": call["call_id"], "tool": name, "ok": True, "evidence": ev_list(call), "result": call["result"]})
                else:
                    M["tool_failures"] += 1
                    fails[name] = fails.get(name, 0) + 1
                    if fails[name] >= B.max_failures_per_tool:
                        state["unavailable"].add(name)
                    close(call, "failed")
                    print(f"[agent] {name} failed after {call['duration_s']:.2f}s: {call['error']}", flush=True)
                    feed({"call_id": call["call_id"], "tool": name, "ok": False, "error_type": call["error_type"],
                          "error": call["error"] + (" (tool now disabled)" if name in state["unavailable"] else "")})
                continue

            # ---- final answer
            errs, clean = validate_assessment(payload, evidence, self.tb.classes)

            ok_tools = {c["tool"] for c in calls if c["ok"]}

            # This identifies required tools that have not succeeded but are still available.
            # If so The harness rejects the premature final answer and asks the LLM to continue investigating.
            fixable = [t for t in self.required if t not in ok_tools and t not in state["unavailable"]]
            if (errs or fixable) and not must_finalize and M["final_rejections"] < B.max_final_rejections:
                M["final_rejections"] += 1
                issues = errs + ([f"no successful call yet to: {', '.join(fixable)}"] if fixable else [])
                print(f"[agent] final assessment rejected; continuing investigation: {'; '.join(issues)}", flush=True)
                log(type="harness", event="final_rejected", detail=issues)
                msgs.append({"role": "user", "content": "FINAL_REJECTED: " + "; ".join(issues) + ". Continue the investigation."})
                continue
            final = {"assessment": clean, "errors": errs}
            print(f"[agent] final assessment received: {clean.get('verdict', 'invalid')}", flush=True)

        # ------------------------------------------------------------ outcome
        ok_tools = {c["tool"] for c in calls if c["ok"]}
        missing = [t for t in self.required if t not in ok_tools]

        if must_finalize and reason is None and missing:
            reason = "tool_call_budget_exhausted"
        if final and final["assessment"]:
            assessment, by = final["assessment"], "agent"
        else:
            reason = reason or "invalid_final_assessment"
            assessment, by = self._fallback(calls, reason, missing), "harness_fallback" # The harness generated a fallback assessment because no valid LLM assessment was available
        if by == "agent" and not missing:
            status, ireason = "completed", None
        else:
            status = "incomplete"
            ireason = reason or ("required_tool_unavailable:" + ",".join(missing)
                                 if all(t in state["unavailable"] for t in missing) else "required_tools_missing:" + ",".join(missing))

        # Update metrics with final values 
        M["wall_seconds"] = round(time.time() - t0, 3)
        M["total_tokens"] = M["prompt_tokens"] + M["completion_tokens"]
        M["llm_seconds"], M["tool_seconds"] = round(M["llm_seconds"], 3), round(M["tool_seconds"], 4)
        M["wait_seconds"] = round(M["wait_seconds"], 3)
        result = {"investigation_id": inv_id, "case_id": case["case_id"], "row_id": case["row_id"],
                  "scenario": case.get("scenario"), "status": status, "incomplete_reason": ireason,
                  "missing_required_tools": missing, "generated_by": by, "assessment": assessment, "metrics": M}

        os.makedirs(self.trace_dir, exist_ok=True)
        path = os.path.join(self.trace_dir, f"{case['case_id']}.json")

        with open(path, "w") as f:
            json.dump({"schema_version": TRACE_SCHEMA, "investigation_id": inv_id, "started_at": started_at,
                       "finished_at": _now(),
                       "case": {k: v for k, v in case.items() if k not in ("truth", "truth_subtype")},
                       "config": {"budget": asdict(self.budget), "required_tools": self.required, "faults": self.faults0,
                                  "backend": self.backend.describe(), "toolbox": self.tb.describe(),
                                  "prompt_version": PROMPT_VERSION, "code_sha256": _code_hashes()},
                       "system_prompt": self.system_prompt, "steps": steps, "calls": calls,
                       "evidence": list(evidence.values()), "result": result},
                      f, indent=1, default=str)
                      
        result["trace_path"] = path
        return result

    # If the LLM fails to produce a valid final assessment, this fallback method generates a low-confidence verdict based on any successful tool calls, particularly the intrusion detector. It summarizes the situation and recommends escalation to a human analyst.
    @staticmethod
    def _fallback(calls, reason, missing):
        ev = []
        for c in calls:
            if c["ok"] and c["tool"] == "run_intrusion_detector" and c["evidence_ids"]:
                r = c["result"]
                ev.append({"evidence_id": c["evidence_ids"][0], "call_id": c["call_id"],
                           "finding": f"Detector predicted {r['predicted_class']} (score "
                                      f"{r['class_scores'][r['predicted_class']]:.2f}, margin {r['margin']:.2f}); not corroborated."})
                break

        return {"verdict": "insufficient_evidence", "confidence": "low",
                "summary": f"Investigation incomplete ({reason}). Missing successful calls: {missing or 'none'}. No reliable verdict.",
                "evidence": ev, "conflicts": [], "limitations": [f"harness fallback: {reason}"],
                "recommended_action": "Escalate to a human analyst."}