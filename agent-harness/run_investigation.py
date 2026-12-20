"""
Investigate ONE network flow and validate the trace.

Pick the flow in one of three ways:
  --scenario conflict [--index 1]     a case of that scenario from <art_dir>/cases.json (see make_cases.py; index default 0)
  --case_id conflict-1                a case by id from <art_dir>/cases.json
  --row_id 241160                     any flow of the evaluation pool, no cases file needed
  --list                              show the cases in cases.json and exit

Examples
  python make_cases.py --art_dir ../netslabs/art_v1
  python run_investigation.py --art_dir ../netslabs/art_v1 --list
  python run_investigation.py --art_dir ../netslabs/art_v1 --scenario standard --backend openai --provider Groq \
      --extra_body '{"reasoning_effort":"none"}' --tpm_limit 7000 --rpm_limit 9 --out_dir runs/standard-0
  python run_investigation.py --art_dir ../netslabs/art_v1 --row_id 241160 --backend rule --out_dir runs/flow
"""
import argparse, json, os
from dataclasses import replace
import pandas as pd
from agent_tools import Toolbox
from verify_trace import verify
from energy import EnergyMeter
from resources import ResourceMeter
from agent_harness import Budget, Investigator, OpenAICompatBackend, ReplayBackend


def select_case(a, tb, ap):

    if a.row_id is not None:
        if a.scenario or a.case_id:
            ap.error("--row_id cannot be combined with --scenario / --case_id")

        pred = pd.read_csv(f"{tb.art_dir}/predictions_{a.split}.csv").set_index("row_id")

        r = pred.loc[a.row_id] if a.row_id in pred.index else None

        return {"case_id": f"flow-{a.row_id}", "scenario": "single", "row_id": a.row_id,
                "truth": None if r is None else r.true_label, "truth_subtype": None if r is None else r.get("attack_type")}

    cases = json.load(open(a.cases_file))

    if a.case_id:
        hit = [c for c in cases if c["case_id"] == a.case_id]
    elif a.scenario:
        hit = [c for c in cases if c["scenario"] == a.scenario]
        if not hit:
            ap.error(f"no cases for scenario {a.scenario!r} in {a.cases_file}; present: {sorted({c['scenario'] for c in cases})}")
        if a.index >= len(hit):
            ap.error(f"scenario {a.scenario!r} has {len(hit)} case(s) (index 0..{len(hit) - 1})")
        hit = [hit[a.index]]
    else:
        ap.error("choose a flow: --scenario, --case_id or --row_id (or --list)")
    if not hit:
        ap.error(f"case id {a.case_id!r} not found in {a.cases_file}")
    return hit[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art_dir", default="artifacts_strat")
    ap.add_argument("--split", default="test")
    ap.add_argument("--cases_file", default=None, help="default: <art_dir>/cases.json")
    ap.add_argument("--list", action="store_true", help="list the cases in --cases_file and exit")
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--index", type=int, default=0, help="which case of the scenario (default 0)")
    ap.add_argument("--case_id", default=None)
    ap.add_argument("--row_id", type=int, default=None)
    ap.add_argument("--backend", choices=["rule", "openai", "replay"], default="rule")
    ap.add_argument("--api_key_env", default="GROQ_API_KEY", help="name of the env var holding the API key")
    ap.add_argument("--provider", default="", help="free text for the report, e.g. the hosting service")
    ap.add_argument("--min_interval", type=float, default=0.0, help="seconds between API requests (rate limits)")
    ap.add_argument("--max_retries", type=int, default=5)
    ap.add_argument("--tpm_limit", type=int, default=0, help="provider tokens-per-minute limit (0 = off)")
    ap.add_argument("--rpm_limit", type=int, default=0, help="provider requests-per-minute limit (0 = off)")
    ap.add_argument("--no_verify", action="store_true", help="skip the automatic trace validation")
    ap.add_argument("--verify_reexecute", action="store_true", help="during validation also re-execute every tool call")
    ap.add_argument("--extra_body", default=None, help='JSON of extra request fields, e.g. \'{"reasoning_format":"hidden"}\'')
    ap.add_argument("--replay_dir", default=None, help="traces folder of an earlier run (backend=replay)")
    ap.add_argument("--base_url", default="https://api.groq.com/openai/v1")
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--json_mode", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=700)
    ap.add_argument("--no_seed", action="store_true", help="do not send a seed (some APIs reject it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="runs/run")
    ap.add_argument("--energy", action="store_true", help="...")
    ap.add_argument("--energy_country", default="LKA", help="...")
    ap.add_argument("--energy_interval", type=int, default=1, help="...")

    for f in ("max_tool_calls", "max_llm_calls", "max_total_tokens", "max_seconds"):
        ap.add_argument(f"--{f}", type=type(getattr(Budget, f)), default=getattr(Budget, f))
    a = ap.parse_args()
    a.cases_file = a.cases_file or f"{a.art_dir}/cases.json"

    if a.list:
        print(pd.DataFrame(json.load(open(a.cases_file)))[["case_id", "scenario", "row_id", "truth", "truth_subtype"]].to_string(index=False))
        return
    try:   # optional: read GROQ_API_KEY etc. from a .env file
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    # tb = Toolbox(a.art_dir, split=a.split)
    meter = EnergyMeter(a.energy, a.energy_country, a.energy_interval)
    res = ResourceMeter(energy_tracker_on=a.energy)
    print(f"[setup] loading toolbox from {a.art_dir} (split={a.split})", flush=True)
    with meter.task("setup"), res.task("setup"):
        tb = Toolbox(a.art_dir, split=a.split)

    case = select_case(a, tb, ap)
    print(f"[setup] selected {case['case_id']} (scenario={case['scenario']}, row_id={case['row_id']})", flush=True)

    if a.backend == "openai":
        be = OpenAICompatBackend(a.base_url, a.model, a.temperature, a.max_tokens, a.seed, json_mode=a.json_mode,
                                 api_key_env=a.api_key_env, send_seed=not a.no_seed, min_interval=a.min_interval,
                                 max_retries=a.max_retries, provider=a.provider, tpm_limit=a.tpm_limit, rpm_limit=a.rpm_limit,
                                 extra_body=json.loads(a.extra_body) if a.extra_body else None)
    else:
        be = ReplayBackend(a.replay_dir)

    budget = Budget(max_tool_calls=a.max_tool_calls, max_llm_calls=a.max_llm_calls,
                    max_total_tokens=a.max_total_tokens, max_seconds=a.max_seconds)
    budget = replace(budget, **case.get("budget", {}))   # scenario-specific budget override
    os.makedirs(a.out_dir, exist_ok=True)

    # r = Investigator(tb, be, budget, faults=case.get("faults"), trace_dir=f"{a.out_dir}/traces").run(case)
    print(f"[investigation] starting with backend={be.describe()} "
          f"(LLM turns={budget.max_llm_calls}, tool calls={budget.max_tool_calls})", flush=True)
    with meter.task("investigation"), res.task("investigation"):
        r = Investigator(tb, be, budget, faults=case.get("faults"), trace_dir=f"{a.out_dir}/traces").run(case)
    print(f"[investigation] finished with status={r['status']}", flush=True)
    energy = meter.finish()

    if energy:
        e, s0 = energy["investigation"], energy["setup"]
        print(f"energy (modelled, ...) investigation ... J (cpu ..., ram ..., ... s)   setup ... J (... s)")

    if not a.no_verify:   # structural validation of the trace just written
        rep = verify(json.load(open(r["trace_path"])), tb, a.verify_reexecute)
        r["trace_valid"], r["trace_warnings"] = rep["valid"], rep["warnings"]
        r["trace_failed_checks"] = [k for k, x in rep["checks"].items() if not x["ok"]]

    v, m = r["assessment"]["verdict"], r["metrics"]
    correct = (v == case["truth"]) if v != "insufficient_evidence" and case.get("truth") else None # Check if the verdict matches the ground truth (if available)

    print(f"case          {case['case_id']}  (scenario {case['scenario']}, row_id {case['row_id']})")
    print(f"status        {r['status']}" + (f"  ({r['incomplete_reason']})" if r["incomplete_reason"] else ""))
    print(f"verdict       {v}  (confidence {r['assessment']['confidence']})")
    print(f"truth         {case.get('truth')}  [evaluation only]  correct={correct}")
    print(f"tool calls    {m['tool_calls']}  (failures {m['tool_failures']}, cache hits {m['cache_hits']})")
    print(f"llm calls     {m['llm_calls']}   tokens {m['total_tokens']}   {m['wall_seconds']}s (waiting for quota {m.get('wait_seconds', 0.0)}s)")
    ri, rs = res.data["investigation"], res.data["setup"]
    print(f"resources     cpu time {ri['cpu_time_s']}s, peak memory {ri['peak_rss_mb']} MB (at start {ri['rss_start_mb']} MB)"
          f"   | setup: cpu {rs['cpu_time_s']}s, peak {rs['peak_rss_mb']} MB")

    if energy:
        e, s0 = energy["investigation"], energy["setup"]
        print(f"energy (modelled, process mode, CPU+RAM only)  investigation {e['energy_j']} J "
              f"(cpu {e['cpu_energy_j']} J, ram {e['ram_energy_j']} J, {e['duration_s']} s)   setup {s0['energy_j']} J ({s0['duration_s']} s)")

    if not a.no_verify:
        print(f"trace valid   {r['trace_valid']}  failed checks {r['trace_failed_checks']}  warnings {len(r['trace_warnings'])}")

    print(f"trace         {r['trace_path']}")
    print(f"backend       {be.describe()}\nmodel id      {tb.model_id}")
    if r["incomplete_reason"] == "llm_backend_error":
        print("The LLM backend failed (quota or connection); see the trace, then run the same command again.")

    json.dump({**{k: v for k, v in r.items() if k != "trace_warnings"}, "truth": case.get("truth"), "correct": correct,
               "energy": energy, "resources": res.summary()}, open(f"{a.out_dir}/result.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()