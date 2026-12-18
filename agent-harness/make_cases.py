"""
Create the test-case file: a list of flows per scenario, saved as cases.json.
Saved by default in the artifact folder (<art_dir>/cases.json), because the cases belong to one set of artifacts.
Run once, then pick any case with run_investigation.py (--scenario / --case_id / --list).

Scenarios (each demonstrates a behaviour required by the assignment):
  standard                  confident, correctly classified flows
  conflict                  misclassified / low-margin flows -> extra calls or insufficient_evidence
  tool_failure_transient    explain_prediction fails once, agent retries
  tool_failure_permanent    explain_prediction always fails -> tool disabled -> incomplete
  invalid_input             unknown row_id -> every tool errors -> incomplete
  budget                    max_tool_calls=2 -> budget exhausted -> incomplete

Each case: {case_id, scenario, row_id, truth, truth_subtype, faults?, budget?}.
`truth` and `truth_subtype` are for offline scoring only; the agent is given the row_id and nothing else.

Example
  python make_cases.py --art_dir ../netslabs/art_v1 --n 3 --seed 0      # writes ../netslabs/art_v1/cases.json
"""
import argparse, json
import numpy as np, pandas as pd
from agent_tools import Toolbox

SCENARIOS = ["standard", "conflict", "tool_failure_transient", "tool_failure_permanent", "invalid_input", "budget"]


def build_cases(tb, scenarios, n, seed):
    rng = np.random.default_rng(seed)
    pred = pd.read_csv(f"{tb.art_dir}/predictions_test.csv").set_index("row_id")
    margin = pred[[c for c in pred if c.startswith("proba_")]].apply(lambda r: np.sort(r.values)[-1] - np.sort(r.values)[-2], axis=1)
    good = pred[(pred.true_label == pred.pred_label) & (pred.confidence >= 0.8)]
    bad = pred[(pred.true_label != pred.pred_label) | (margin < tb.low_margin)]

    def pick(df, k, by_class=True):
        if df.empty:
            return []
        if not by_class:
            return [int(x) for x in rng.choice(df.index, size=min(k, len(df)), replace=False)]
        pools = [list(rng.permutation(g.index)) for _, g in df.groupby("true_label")]
        ids, j = [], 0
        while len(ids) < k and any(pools):
            p = pools[j % len(pools)]
            if p:
                ids.append(int(p.pop()))
            j += 1
        return ids

    cases = []

    def add(sc, i, row_id, **kw):
        r = pred.loc[row_id] if row_id in pred.index else None
        cases.append({"case_id": f"{sc}-{i}", "scenario": sc, "row_id": int(row_id),
                      "truth": None if r is None else r.true_label,
                      "truth_subtype": None if r is None else r.get("attack_type"), **kw})

    for sc in scenarios:
        if sc == "standard":
            for i, rid in enumerate(pick(good, n)):
                add(sc, i, rid)
        elif sc == "conflict":
            for i, rid in enumerate(pick(bad, n, by_class=False)):
                add(sc, i, rid)
        elif sc in ("tool_failure_transient", "tool_failure_permanent"):
            for i, rid in enumerate(pick(good, 1)):
                add(sc, i, rid, faults={"explain_prediction": 1 if sc.endswith("transient") else 99})
        elif sc == "invalid_input":
            add(sc, 0, 999999999)
        elif sc == "budget":
            for i, rid in enumerate(pick(good, 1)):
                add(sc, i, rid, budget={"max_tool_calls": 2})
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scenarios", nargs="*", default=SCENARIOS, choices=SCENARIOS)
    ap.add_argument("--n", type=int, default=3, help="cases for the standard and conflict scenarios (others get 1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: <art_dir>/cases.json")
    a = ap.parse_args()

    out = a.out or f"{a.art_dir}/cases.json"
    cases = build_cases(Toolbox(a.art_dir, split=a.split), a.scenarios, a.n, a.seed)
    json.dump(cases, open(out, "w"), indent=1, default=str)
    
    print(pd.DataFrame(cases)[["case_id", "scenario", "row_id", "truth", "truth_subtype"]].to_string(index=False))
    print(f"\n{len(cases)} cases saved to {out}")


if __name__ == "__main__":
    main()