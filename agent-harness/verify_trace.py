"""
Validate investigation traces (schema trace-v2) and, optionally, re-execute their tool calls.

  python verify_trace.py runs/groq/traces/standard-0.json --art_dir artifacts_holdout --reexecute --review review.md
  python verify_trace.py --run_dir runs/groq --case standard-0 --art_dir artifacts_holdout --reexecute
  python verify_trace.py --run_dir runs/groq --art_dir artifacts_holdout          # every trace of a run

Structural checks (FAIL = traceability broken):
  schema         required fields on every call, unique ids, parsable timestamps, end >= start
  integrity      stored result matches its SHA-256; every successful call stores a result
  required_tools every required tool has a successful EXECUTED call (or the trace declares itself incomplete,
                 consistently); status 'completed' with a missing tool is a failure
  evidence       every evidence id belongs to a successful call and its path resolves inside the stored result
  citations      every cited evidence id resolves to a returned result; call_id matches; verdict is grounded
  cache          cached calls point to an earlier executed call with the same tool, args and result hash
  narrative      tool names written in the final narrative must have a successful call
  reexecute      (--reexecute) re-runs each executed successful call with the recorded arguments and compares
                 the new result with the stored one (same model id required)
Warnings (need a human):
  numbers        a decimal number in a finding that appears nowhere in the cited evidence
Structural validity does NOT prove the findings are true: use --review to write a claim-vs-evidence sheet.
"""
import argparse, glob, json, math, os, re, sys
from datetime import datetime

REQUIRED_CALL_FIELDS = ["call_id", "investigation_id", "tool", "args", "status", "started_at", "ended_at",
                        "duration_s", "ok", "executed", "cached", "cached_from", "result_sha256", "evidence_ids"]
TOOL_NAMES = ["run_intrusion_detector", "inspect_traffic", "explain_prediction", "retrieve_security_knowledge"]
ALIASES = {"SHAP": "explain_prediction"}


def _num_leaves(x, out):
    if isinstance(x, bool):
        return
    if isinstance(x, (int, float)):
        out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            _num_leaves(v, out)
    elif isinstance(x, list):
        for v in x:
            _num_leaves(v, out)


def _same(a, b, tol=1e-6):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    return a == b


def _first_diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}/{k} missing on one side"
            d = _first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path} length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_diff(x, y, f"{path}/{i}")
            if d:
                return d
        return None
    return None if _same(a, b) else f"{path}: stored {a!r} vs rerun {b!r}"


def verify(trace, toolbox=None, reexecute=False):
    """Returns {"valid": bool, "checks": {name: {"ok": bool, "details": [...]}}, "warnings": [...]}."""
    from agent_tools import result_hash, resolve_pointer
    checks, warnings = {}, []

    def chk(name, problems):
        checks[name] = {"ok": not problems, "details": problems}

    calls, evidence = trace.get("calls", []), trace.get("evidence", [])
    result, cfg = trace.get("result", {}), trace.get("config", {})
    by_id = {c.get("call_id"): c for c in calls}
    ev_by_id = {e.get("evidence_id"): e for e in evidence}

    # ---- schema
    p = []
    if trace.get("schema_version") != "trace-v2":
        p.append(f"schema_version is {trace.get('schema_version')!r}, expected 'trace-v2'")
    if not trace.get("investigation_id"):
        p.append("missing investigation_id")
    if len(by_id) != len(calls):
        p.append("duplicate call ids")
    if len(ev_by_id) != len(evidence):
        p.append("duplicate evidence ids")
    for c in calls:
        miss = [f for f in REQUIRED_CALL_FIELDS if f not in c]
        if miss:
            p.append(f"{c.get('call_id')}: missing fields {miss}")
            continue
        if c["investigation_id"] != trace.get("investigation_id"):
            p.append(f"{c['call_id']}: investigation_id differs from the trace")
        try:
            t0, t1 = datetime.fromisoformat(c["started_at"]), datetime.fromisoformat(c["ended_at"])
            if t1 < t0:
                p.append(f"{c['call_id']}: ended_at before started_at")
        except Exception:
            p.append(f"{c['call_id']}: unparsable timestamps")
        if c["status"] not in ("success", "failed", "rejected", "cached"):
            p.append(f"{c['call_id']}: unknown status {c['status']!r}")
        if c["duration_s"] is None or c["duration_s"] < 0:
            p.append(f"{c['call_id']}: invalid duration")
    chk("schema", p)

    # ---- integrity
    p = []
    for c in calls:
        if c.get("ok"):
            if c.get("result") is None:
                p.append(f"{c['call_id']}: successful call without stored result")
            elif result_hash(c["result"]) != c.get("result_sha256"):
                p.append(f"{c['call_id']}: stored result does not match its SHA-256 (modified?)")
    chk("integrity", p)

    # ---- required tools
    p = []
    required = cfg.get("required_tools", TOOL_NAMES)
    done = {c["tool"] for c in calls if c.get("ok") and c.get("executed")}
    missing = [t for t in required if t not in done]
    declared = result.get("missing_required_tools", [])
    if result.get("status") == "completed" and missing:
        p.append(f"status is 'completed' but no successful executed call to: {missing}")
    if result.get("status") == "incomplete" and sorted(missing) != sorted(declared):
        p.append(f"declared missing tools {declared} differ from the trace ({missing})")
    if result.get("status") not in ("completed", "incomplete"):
        p.append(f"unknown investigation status {result.get('status')!r}")
    chk("required_tools", p)
    checks["required_tools"]["note"] = (f"all {len(required)} required tools executed successfully" if not missing
                                        else f"incomplete as declared; missing: {missing}")

    # ---- evidence registry
    p = []
    for e in evidence:
        c = by_id.get(e.get("call_id"))
        if not c or not c.get("ok") or c.get("cached") or not c.get("executed"):
            p.append(f"{e.get('evidence_id')}: not attached to a successful executed call")
            continue
        try:
            resolve_pointer(c["result"], e["path"])
        except Exception:
            p.append(f"{e['evidence_id']}: path {e['path']!r} does not resolve in {c['call_id']}'s result")
    for c in calls:
        for eid in c.get("evidence_ids", []):
            if eid not in ev_by_id:
                p.append(f"{c['call_id']}: lists unknown evidence id {eid}")
    chk("evidence", p)

    # ---- citations in the final assessment
    p = []
    a = result.get("assessment", {})
    items = a.get("evidence", [])
    for it in items:
        e = ev_by_id.get(it.get("evidence_id"))
        if not e:
            p.append(f"cited evidence id {it.get('evidence_id')!r} does not resolve to a returned result")
        elif it.get("call_id") != e["call_id"]:
            p.append(f"{it['evidence_id']}: call_id {it.get('call_id')!r} does not match {e['call_id']!r}")
        if not str(it.get("finding", "")).strip():
            p.append(f"{it.get('evidence_id')}: empty finding")
    if a.get("verdict") not in (None, "insufficient_evidence") and not items:
        p.append(f"verdict {a.get('verdict')!r} cites no evidence")
    if not a:
        p.append("no assessment")
    chk("citations", p)
    checks["citations"]["note"] = f"{len(items)} cited evidence items, generated_by={result.get('generated_by')}"

    # ---- cache
    p = []
    for c in calls:
        if c.get("cached"):
            o = by_id.get(c.get("cached_from"))
            if not o or not o.get("executed") or not o.get("ok"):
                p.append(f"{c['call_id']}: cached_from {c.get('cached_from')!r} is not an executed successful call")
            elif (o["tool"], json.dumps(o["args"], sort_keys=True)) != (c["tool"], json.dumps(c["args"], sort_keys=True)):
                p.append(f"{c['call_id']}: tool/args differ from origin {o['call_id']}")
            elif o["result_sha256"] != c["result_sha256"]:
                p.append(f"{c['call_id']}: result hash differs from origin {o['call_id']}")
            elif int(o["call_id"][1:]) >= int(c["call_id"][1:]):
                p.append(f"{c['call_id']}: origin {o['call_id']} is not an earlier call")
        elif c.get("cached_from"):
            p.append(f"{c['call_id']}: cached_from set but cached is false")
    chk("cache", p)
    checks["cache"]["note"] = f"{sum(1 for c in calls if c.get('cached'))} cached call(s) marked with origin"

    # ---- narrative mentions of tools
    p = []
    ran = {c["tool"] for c in calls if c.get("ok")}
    # claims only (summary, findings, action). Limitations/conflicts may name a tool that failed, and the harness's
    # own fallback text names missing tools to say they are missing - neither is a claim of execution.
    text = "" if result.get("generated_by") == "harness_fallback" else \
        " ".join([a.get("summary", "")] + [i.get("finding", "") for i in items] + [a.get("recommended_action", "")])
    for t in TOOL_NAMES:
        if t in text and t not in ran:
            p.append(f"narrative mentions {t} but the trace has no successful call to it")
    for alias, t in ALIASES.items():
        if re.search(rf"\b{alias}\b", text) and t not in ran:
            warnings.append(f"narrative mentions '{alias}' but {t} has no successful call")
    chk("narrative", p)

    # ---- number support (warnings only)
    for it in items:
        e = ev_by_id.get(it.get("evidence_id"))
        c = by_id.get(e["call_id"]) if e else None
        if not c or c.get("result") is None:
            continue
        try:
            data = resolve_pointer(c["result"], e["path"])
        except Exception:
            continue
        leaves = []
        _num_leaves(data, leaves)
        for m in re.finditer(r"(?<![A-Za-z0-9_.])[-+]?\d+\.\d+", it.get("finding", "")):
            tok = m.group(0)
            d = len(tok.split(".")[1])
            val = float(tok)
            if not any(abs(round(x, d) - val) <= 10 ** -d * 0.51 or abs(abs(round(x, d)) - abs(val)) <= 10 ** -d * 0.51 for x in leaves):
                warnings.append(f"{it['evidence_id']}: number {tok} in the finding is not found in the cited evidence")

    # ---- re-execution
    if reexecute:
        p, n_ok, n_cmp = [], 0, 0
        if toolbox is None:
            p.append("no toolbox available (pass --art_dir)")
        else:
            tid = cfg.get("toolbox", {}).get("model_id")
            if tid and tid != toolbox.model_id:
                p.append(f"model id differs: trace {tid}, loaded {toolbox.model_id}")
            else:
                for c in calls:
                    if not (c.get("executed") and c.get("ok")):
                        continue
                    n_cmp += 1
                    try:
                        new = toolbox.execute(c["tool"], toolbox.validate(c["tool"], c["args"]))
                    except Exception as ex:
                        p.append(f"{c['call_id']} {c['tool']}: re-execution raised {type(ex).__name__}: {ex}")
                        continue
                    if result_hash(new) == c["result_sha256"] or _same(new, c["result"]):
                        n_ok += 1
                    else:
                        p.append(f"{c['call_id']} {c['tool']}: result differs on re-execution at {_first_diff(c['result'], new)}")
        chk("reexecute", p)
        checks["reexecute"]["note"] = f"{n_ok} of {n_cmp} executed calls reproduced identically"

    valid = all(v["ok"] for v in checks.values())
    return {"investigation_id": trace.get("investigation_id"), "case_id": trace.get("case", {}).get("case_id"),
            "valid": valid, "checks": checks, "warnings": warnings}


def review_markdown(trace):
    """Claim-vs-evidence sheet for the manual factual review."""
    from agent_tools import resolve_pointer
    by_id = {c["call_id"]: c for c in trace["calls"]}
    ev = {e["evidence_id"]: e for e in trace["evidence"]}
    r, a = trace["result"], trace["result"]["assessment"]
    out = [f"# Review sheet - {trace['case']['case_id']} (investigation {trace['investigation_id']})", "",
           f"* status: **{r['status']}**  ({r.get('incomplete_reason') or 'ok'})  generated by: {r['generated_by']}",
           f"* verdict: **{a['verdict']}**, confidence {a['confidence']}",
           f"* summary: {a['summary']}", f"* conflicts: {a.get('conflicts') or '-'}", f"* limitations: {a.get('limitations') or '-'}", "",
           "Tick each box only after comparing the claim with the stored evidence.", ""]
    for it in a["evidence"]:
        e = ev.get(it["evidence_id"])
        out += [f"## {it['evidence_id']}", f"- [ ] claim supported by the evidence", f"- **Claim:** {it['finding']}"]
        if e:
            data = resolve_pointer(by_id[e["call_id"]]["result"], e["path"])
            snippet = json.dumps(data, indent=1, default=str)
            out += [f"- **Evidence ({e['tool']}, {e['kind']}, path `{e['path'] or '/'}`):** {e['summary']}",
                    "```json", snippet[:1500] + ("\n...[truncated]" if len(snippet) > 1500 else ""), "```"]
        else:
            out += ["- evidence id does not resolve!"]
        out.append("")
    return "\n".join(out)


def _print(rep, verbose=True):
    print(f"\n{'VALID' if rep['valid'] else 'INVALID'}  {rep['case_id']}  (investigation {rep['investigation_id']})")
    for name, c in rep["checks"].items():
        print(f"  [{'ok' if c['ok'] else 'FAIL'}] {name:15s} {c.get('note', '')}")
        for d in c["details"][:10]:
            print(f"        - {d}")
    for w in rep["warnings"][:10]:
        print(f"  [warn] {w}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="*", help="trace JSON file(s)")
    ap.add_argument("--run_dir", default=None, help="run folder containing traces/")
    ap.add_argument("--case", default=None, help="case id inside --run_dir")
    ap.add_argument("--art_dir", default=None, help="Part 1 artifacts folder (needed for --reexecute)")
    ap.add_argument("--split", default=None)
    ap.add_argument("--reexecute", action="store_true", help="re-run every executed tool call and compare")
    ap.add_argument("--review", default=None, help="write the claim-vs-evidence review sheet (markdown); one trace only")
    ap.add_argument("--json", default=None, help="write the validation report(s) as JSON")
    a = ap.parse_args()
    files = list(a.traces)
    if a.run_dir:
        files += [os.path.join(a.run_dir, "traces", f"{a.case}.json")] if a.case else sorted(glob.glob(os.path.join(a.run_dir, "traces", "*.json")))
    if not files:
        ap.error("give trace files or --run_dir")
    tb = None
    if a.reexecute:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from agent_tools import Toolbox
        first = json.load(open(files[0]))
        art = a.art_dir or first["config"]["toolbox"].get("art_dir")
        tb = Toolbox(art, split=a.split or first["config"]["toolbox"].get("split", "test"))
    reports = []
    for f in files:
        trace = json.load(open(f))
        rep = verify(trace, tb, a.reexecute)
        reports.append(rep)
        _print(rep)
        if a.review and len(files) == 1:
            open(a.review, "w").write(review_markdown(trace))
            print(f"  review sheet written to {a.review}")
    if a.json:
        json.dump(reports, open(a.json, "w"), indent=1)
    bad = [r["case_id"] for r in reports if not r["valid"]]
    print(f"\n{len(reports) - len(bad)}/{len(reports)} traces valid" + (f"; INVALID: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()