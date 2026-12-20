"""
Agent harness: registers tools, keeps investigation state, enforces budgets, validates every
model output, retains failed calls, and records a full trace (timings + token counts).

Protocol: each turn the LLM returns ONE JSON object
   {"thought": ..., "action": "tool",  "tool": <name>, "args": {...}}
   {"thought": ..., "action": "final", "assessment": {...}}
The model chooses tool order, arguments and follow-ups; the harness only validates and executes.
"""
import json, os, re, time
from dataclasses import dataclass, asdict
from agent_tools import ToolError

PROMPT_VERSION = "v1"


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


# ============================================================================ LLM backends
class LLMBackend:
    name = "base"
    max_tokens = 700

    def chat(self, messages, state=None):
        raise NotImplementedError

    def describe(self):
        return {"backend": self.name}


def _est_tokens(msgs_or_text):
    if isinstance(msgs_or_text, str):
        return max(1, len(msgs_or_text) // 4)
    return max(1, sum(len(m["content"]) for m in msgs_or_text) // 4)


class OpenAICompatBackend(LLMBackend):
    """Any local OpenAI-compatible server for an open-weights model (Ollama, vLLM, llama.cpp server)."""
    name = "openai_compatible_local"

    def __init__(self, base_url, model, temperature=0.0, max_tokens=700, seed=0, timeout=300, json_mode=False):
        self.base_url, self.model, self.temperature = base_url.rstrip("/"), model, temperature
        self.max_tokens, self.seed, self.timeout, self.json_mode = max_tokens, seed, timeout, json_mode

    def chat(self, messages, state=None):
        import requests
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature,
                   "max_tokens": self.max_tokens, "seed": self.seed}
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        text = j["choices"][0]["message"].get("content") or ""
        u = j.get("usage") or {}
        return {"text": text, "prompt_tokens": u.get("prompt_tokens") or _est_tokens(messages),
                "completion_tokens": u.get("completion_tokens") or _est_tokens(text)}

    def describe(self):
        return {"backend": self.name, "base_url": self.base_url, "model": self.model,
                "temperature": self.temperature, "max_tokens": self.max_tokens, "seed": self.seed,
                "json_mode": self.json_mode}


class HFLocalBackend(LLMBackend):
    """Hugging Face transformers, weights loaded from a local directory. (Not exercised in my tests.)"""
    name = "hf_transformers_local"

    def __init__(self, model_path, max_tokens=700, temperature=0.0, load_in_4bit=False, dtype="auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.model_path, self.max_tokens, self.temperature = model_path, max_tokens, temperature
        self.load_in_4bit, self.dtype = load_in_4bit, dtype
        self.tok = AutoTokenizer.from_pretrained(model_path)
        kw = {"torch_dtype": dtype, "device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kw)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def chat(self, messages, state=None):
        enc = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        ids = enc["input_ids"].to(self.model.device)
        kw = {"do_sample": self.temperature > 0, "pad_token_id": self.tok.eos_token_id}
        if self.temperature > 0:
            kw["temperature"] = self.temperature
        out = self.model.generate(ids, max_new_tokens=self.max_tokens, **kw)
        new = out[0, ids.shape[1]:]
        return {"text": self.tok.decode(new, skip_special_tokens=True),
                "prompt_tokens": int(ids.shape[1]), "completion_tokens": int(new.shape[0])}

    def describe(self):
        return {"backend": self.name, "model_path": self.model_path, "parameters": self.n_params,
                "load_in_4bit": self.load_in_4bit, "dtype": str(self.dtype),
                "temperature": self.temperature, "max_new_tokens": self.max_tokens}


class RulePolicyBackend(LLMBackend):
    """Deterministic, non-LLM policy. Used to test the harness without a model and as a non-LLM
    reference baseline. It is NOT the submitted agent."""
    name = "rule_policy"
    max_tokens = 0
    WORDS = {"dos": "denial of service flood", "probe": "port scan reconnaissance",
             "bruteforce": "brute force password guessing login", "benign": "dataset benign traffic"}

    def describe(self):
        return {"backend": self.name, "note": "deterministic rules, no LLM"}

    def _out(self, obj, messages):
        text = json.dumps(obj)
        return {"text": text, "prompt_tokens": _est_tokens(messages), "completion_tokens": _est_tokens(text)}

    def chat(self, messages, state=None):
        rid = state["case"]["row_id"]
        ok = {}
        for c in state["calls"]:
            if c["ok"]:
                ok.setdefault(c["tool"], []).append(c)
        bad = state["unavailable"]

        def call(tool, args, why):
            return self._out({"thought": why, "action": "tool", "tool": tool, "args": args}, messages)

        for t in ("run_intrusion_detector", "inspect_traffic", "explain_prediction"):
            if t not in ok and t not in bad:
                return call(t, {"row_id": rid}, f"Gather evidence with {t}.")
        det = ok["run_intrusion_detector"][0]["result"] if "run_intrusion_detector" in ok else None
        insp = ok["inspect_traffic"][0] if "inspect_traffic" in ok else None
        exp = ok["explain_prediction"][0] if "explain_prediction" in ok else None
        if "retrieve_security_knowledge" not in ok and "retrieve_security_knowledge" not in bad:
            q = self.WORDS.get(det["predicted_class"], "network") if det else "network flow"
            if insp:
                q += " " + str(insp["result"]["categorical_values"].get("conn_state", ""))
            return call("retrieve_security_knowledge", {"query": q}, "Look up guidance on the suspected behaviour.")
        if det and det["low_confidence"]:   # conflicting / weak evidence -> extra purposeful calls
            run = det["runner_up"]
            if not any(c["tool"] == "explain_prediction" and c["args"].get("target_class") == run for c in state["calls"]) \
                    and "explain_prediction" not in bad:
                return call("explain_prediction", {"row_id": rid, "target_class": run},
                            f"Low detector margin: explain competing class {run}.")
            if not any(c["tool"] == "retrieve_security_knowledge" and self.WORDS.get(run, "x") in c["args"]["query"]
                       for c in state["calls"]) and "retrieve_security_knowledge" not in bad:
                return call("retrieve_security_knowledge", {"query": self.WORDS.get(run, run)},
                            f"Check guidance for the competing class {run}.")
        ev = []
        if det:
            c = ok["run_intrusion_detector"][0]
            ev.append({"call_id": c["call_id"], "finding": f"Detector predicts {det['predicted_class']} with score "
                       f"{det['class_scores'][det['predicted_class']]:.2f} (margin {det['margin']:.2f} over {det['runner_up']})."})
        if insp:
            r = insp["result"]
            ev.append({"call_id": insp["call_id"], "finding": f"{r['n_numeric_features_outside_benign_p01_p99']} of "
                       f"{r['n_numeric_features']} numeric features lie outside the benign 1-99 percentile range."})
        if exp:
            f0 = exp["result"]["top_features"][0]
            ev.append({"call_id": exp["call_id"], "finding": f"Top SHAP feature for {exp['result']['target_class']}: "
                       f"{f0['feature']}={f0['value']} ({f0['contribution']:+.3f})."})
        if "retrieve_security_knowledge" in ok:
            k = ok["retrieve_security_knowledge"][0]
            ev.append({"call_id": k["call_id"], "finding": "Guidance retrieved: " +
                       ", ".join(p["passage_id"] for p in k["result"]["passages"])})
        if not det:
            a = {"verdict": "insufficient_evidence", "confidence": "low", "summary": "Detector unavailable.",
                 "evidence": ev, "conflicts": [], "limitations": ["no detector result"]}
        elif det["low_confidence"]:
            a = {"verdict": "insufficient_evidence", "confidence": "low",
                 "summary": f"Detector is uncertain between {det['predicted_class']} and {det['runner_up']}; "
                            "additional explanation and guidance did not resolve it.",
                 "evidence": ev, "conflicts": [f"top-2 classes close (margin {det['margin']:.2f})"],
                 "limitations": ["detector may be unreliable on unseen variants"]}
        else:
            top = det["class_scores"][det["predicted_class"]]
            a = {"verdict": det["predicted_class"], "confidence": "high" if top >= 0.8 else "medium",
                 "summary": f"Flow classified as {det['predicted_class']}; evidence consistent.",
                 "evidence": ev, "conflicts": [], "limitations": []}
        return self._out({"thought": "Enough evidence.", "action": "final", "assessment": a}, messages)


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
Final answer: {"thought": "...", "action": "final", "assessment": {"verdict": "<__CLASSES__|insufficient_evidence>", "confidence": "low|medium|high", "summary": "<=80 words", "evidence": [{"call_id": "c2", "finding": "specific observation quoted from that call's result"}], "conflicts": ["..."], "limitations": ["..."], "recommended_action": "..."}}
Every evidence item must cite the call_id of a successful call."""


def build_system_prompt(toolbox, budget):
    tools = []
    for name, s in toolbox.specs.items():
        args = {k: {kk: vv for kk, vv in v.items() if kk in ("type", "enum", "default", "description")}
                for k, v in s["schema"]["properties"].items()}
        tools.append(json.dumps({"name": name, "description": s["description"], "args": args,
                                 "required": s["schema"]["required"]}))
    return (SYSTEM_TEMPLATE.replace("__CLASSES__", "|".join(toolbox.classes)).replace("__TOOLS__", "\n".join(tools))
            .replace("__MAXTOOLS__", str(budget.max_tool_calls)).replace("__MAXTURNS__", str(budget.max_llm_calls)))


# ============================================================================ parsing / validation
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
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object")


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


def validate_assessment(a, calls, classes):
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
    okids = {c["call_id"] for c in calls if c["ok"]}
    clean_ev = []
    for e in ev:
        if not isinstance(e, dict) or not isinstance(e.get("finding"), str):
            errs.append("each evidence item needs call_id and finding")
        elif e.get("call_id") not in okids:
            errs.append(f"evidence cites call_id {e.get('call_id')!r}, not a successful call (valid: {sorted(okids)})")
        else:
            clean_ev.append({"call_id": e["call_id"], "finding": e["finding"][:400]})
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
        faults = dict(self.faults0)
        calls, steps = [], []
        state = {"case": case, "calls": calls, "unavailable": set()}
        msgs = [{"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"ALERT {case['case_id']}: an intrusion-detection alert was raised for the "
                 f"network flow with row_id={case['row_id']}. Investigate it and produce the final assessment."}]
        M = dict(llm_calls=0, tool_calls=0, tool_failures=0, cache_hits=0, invalid_actions=0, final_rejections=0,
                 prompt_tokens=0, completion_tokens=0, llm_seconds=0.0, tool_seconds=0.0)
        fails, must_finalize, reason, final = {}, False, None, None

        def log(**kw):
            kw["t"] = round(time.time() - t0, 3)
            steps.append(kw)

        def feed(obj):
            s = json.dumps(obj, separators=(",", ":"), default=str)
            if len(s) > B.max_result_chars:
                s = s[:B.max_result_chars] + "...[truncated]"
            left = {"tool_calls_left": B.max_tool_calls - M["tool_calls"], "turns_left": B.max_llm_calls - M["llm_calls"]}
            msgs.append({"role": "user", "content": f"TOOL_RESULT {s}\nBUDGET {json.dumps(left)}"})

        while final is None:
            reason = self._budget_reason(M, t0, msgs)
            if reason:
                break
            ts = time.time()
            try:
                out = self.backend.chat(msgs, state)
            except Exception as e:
                log(type="llm_error", error=f"{type(e).__name__}: {e}")
                reason = "llm_backend_error"
                break
            dt = time.time() - ts
            M["llm_calls"] += 1
            M["llm_seconds"] += dt
            M["prompt_tokens"] += out["prompt_tokens"]
            M["completion_tokens"] += out["completion_tokens"]
            text = out["text"]
            msgs.append({"role": "assistant", "content": text})
            log(type="llm", seconds=round(dt, 3), prompt_tokens=out["prompt_tokens"],
                completion_tokens=out["completion_tokens"], raw=text[:1500])
            try:
                kind, payload = parse_action(extract_json(text))
            except Exception as e:
                M["invalid_actions"] += 1
                log(type="harness", event="invalid_output", detail=str(e))
                if M["invalid_actions"] > B.max_invalid_actions:
                    reason = "too_many_invalid_actions"
                    break
                msgs.append({"role": "user", "content": f"INVALID_OUTPUT ({e}). Reply with exactly one JSON object as specified."})
                continue

            if kind == "tool":
                name, args = payload
                if must_finalize:
                    reason = "tool_call_budget_exhausted"
                    break
                call = {"call_id": f"c{len(calls) + 1}", "tool": name, "args": args, "ok": False, "executed": False,
                        "cached": False, "seconds": 0.0, "error_type": None, "error": None, "result": None}
                calls.append(call)
                try:
                    call["args"] = norm = self.tb.validate(name, args)
                except ToolError as e:
                    call["error_type"] = "invalid_arguments" if name in self.tb.tool_names else "unknown_tool"
                    call["error"] = str(e)
                    M["invalid_actions"] += 1
                    log(type="tool", **{k: call[k] for k in ("call_id", "tool", "ok", "error_type", "error")})
                    feed({"call_id": call["call_id"], "tool": name, "ok": False, "error_type": call["error_type"], "error": call["error"]})
                    if M["invalid_actions"] > B.max_invalid_actions:
                        reason = "too_many_invalid_actions"
                        break
                    continue
                if name in state["unavailable"]:
                    call["error_type"], call["error"] = "tool_disabled", "tool disabled after repeated failures; do not call it again"
                    log(type="tool", **{k: call[k] for k in ("call_id", "tool", "ok", "error_type", "error")})
                    feed({"call_id": call["call_id"], "tool": name, "ok": False, "error_type": call["error_type"], "error": call["error"]})
                    continue
                prior = next((c for c in calls[:-1] if c["ok"] and c["tool"] == name and c["args"] == norm), None)
                if prior is not None:   # identical successful call already made: reuse, do not re-execute
                    call.update(ok=True, cached=True, result=prior["result"])
                    M["cache_hits"] += 1
                    log(type="tool", call_id=call["call_id"], tool=name, ok=True, cached=True, args=norm)
                    feed({"call_id": call["call_id"], "tool": name, "ok": True, "cached_from": prior["call_id"], "result": prior["result"]})
                    continue
                if M["tool_calls"] >= B.max_tool_calls:
                    must_finalize = True
                    call["error_type"], call["error"] = "tool_call_budget_exhausted", "no tool calls left"
                    log(type="tool", **{k: call[k] for k in ("call_id", "tool", "ok", "error_type", "error")})
                    msgs.append({"role": "user", "content": "TOOL_BUDGET_EXHAUSTED: no tool calls left. Give your final answer now with the evidence you have (use insufficient_evidence if it is not enough)."})
                    continue
                M["tool_calls"] += 1
                call["executed"] = True
                ts = time.time()
                try:
                    if faults.get(name, 0) > 0:
                        faults[name] -= 1
                        raise RuntimeError("simulated tool failure (fault injection)")
                    call["result"] = self.tb.execute(name, norm)
                    call["ok"] = True
                except ToolError as e:
                    call["error_type"], call["error"] = "tool_error", str(e)
                except Exception as e:
                    call["error_type"], call["error"] = "tool_failure", f"{type(e).__name__}: {e}"
                call["seconds"] = round(time.time() - ts, 4)
                M["tool_seconds"] += call["seconds"]
                if call["ok"]:
                    log(type="tool", call_id=call["call_id"], tool=name, ok=True, args=norm, seconds=call["seconds"])
                    feed({"call_id": call["call_id"], "tool": name, "ok": True, "result": call["result"]})
                else:
                    M["tool_failures"] += 1
                    fails[name] = fails.get(name, 0) + 1
                    if fails[name] >= B.max_failures_per_tool:
                        state["unavailable"].add(name)
                    log(type="tool", call_id=call["call_id"], tool=name, ok=False, args=norm,
                        error_type=call["error_type"], error=call["error"], seconds=call["seconds"])
                    feed({"call_id": call["call_id"], "tool": name, "ok": False, "error_type": call["error_type"],
                          "error": call["error"] + (" (tool now disabled)" if name in state["unavailable"] else "")})
                continue

            # ---- final answer
            errs, clean = validate_assessment(payload, calls, self.tb.classes)
            ok_tools = {c["tool"] for c in calls if c["ok"]}
            fixable = [t for t in self.required if t not in ok_tools and t not in state["unavailable"]]
            if (errs or fixable) and not must_finalize and M["final_rejections"] < B.max_final_rejections:
                M["final_rejections"] += 1
                issues = errs + ([f"no successful call yet to: {', '.join(fixable)}"] if fixable else [])
                log(type="harness", event="final_rejected", detail=issues)
                msgs.append({"role": "user", "content": "FINAL_REJECTED: " + "; ".join(issues) + ". Continue the investigation."})
                continue
            final = {"assessment": clean, "errors": errs}

        # ------------------------------------------------------------ outcome
        ok_tools = {c["tool"] for c in calls if c["ok"]}
        missing = [t for t in self.required if t not in ok_tools]
        if must_finalize and reason is None and missing:
            reason = "tool_call_budget_exhausted"
        if final and final["assessment"]:
            assessment, by = final["assessment"], "agent"
        else:
            reason = reason or "invalid_final_assessment"
            assessment, by = self._fallback(calls, reason, missing), "harness_fallback"
        if by == "agent" and not missing:
            status, ireason = "completed", None
        else:
            status = "incomplete"
            ireason = reason or ("required_tool_unavailable:" + ",".join(missing)
                                 if all(t in state["unavailable"] for t in missing) else "required_tools_missing:" + ",".join(missing))
        M["wall_seconds"] = round(time.time() - t0, 3)
        M["total_tokens"] = M["prompt_tokens"] + M["completion_tokens"]
        M["llm_seconds"], M["tool_seconds"] = round(M["llm_seconds"], 3), round(M["tool_seconds"], 4)
        result = {"case_id": case["case_id"], "row_id": case["row_id"], "scenario": case.get("scenario"),
                  "status": status, "incomplete_reason": ireason, "missing_required_tools": missing,
                  "generated_by": by, "assessment": assessment, "metrics": M}
        os.makedirs(self.trace_dir, exist_ok=True)
        path = os.path.join(self.trace_dir, f"{case['case_id']}.json")
        with open(path, "w") as f:
            json.dump({"case": {k: v for k, v in case.items() if k not in ("truth", "truth_subtype")},
                       "config": {"budget": asdict(self.budget), "required_tools": self.required, "faults": self.faults0,
                                  "backend": self.backend.describe(), "toolbox": self.tb.describe(),
                                  "prompt_version": PROMPT_VERSION},
                       "system_prompt": self.system_prompt, "steps": steps, "calls": calls, "result": result},
                      f, indent=1, default=str)
        result["trace_path"] = path
        return result

    @staticmethod
    def _fallback(calls, reason, missing):
        ev = []
        for c in calls:
            if c["ok"] and c["tool"] == "run_intrusion_detector":
                r = c["result"]
                ev.append({"call_id": c["call_id"], "finding": f"Detector predicted {r['predicted_class']} (score "
                           f"{r['class_scores'][r['predicted_class']]:.2f}, margin {r['margin']:.2f}); not corroborated."})
                break
        return {"verdict": "insufficient_evidence", "confidence": "low",
                "summary": f"Investigation incomplete ({reason}). Missing successful calls: {missing or 'none'}. No reliable verdict.",
                "evidence": ev, "conflicts": [], "limitations": [f"harness fallback: {reason}"],
                "recommended_action": "Escalate to a human analyst."}
