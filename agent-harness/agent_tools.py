"""
Tools for the evidence-based network-intrusion investigation agent.

Four tools, all executing real code on the artifacts written by part1_train_detector.py:
  run_intrusion_detector   (mandatory)  trained Random Forest -> class, class scores, model id
  inspect_traffic                       records + stats vs benign reference (+ same-source context)
  explain_prediction                    local SHAP (TreeExplainer) explanation for a target class
  retrieve_security_knowledge           TF-IDF search over a small local passage collection

Ground-truth labels (true_label, attack_type, attack_category, traffic_type) are NEVER exposed to
the agent; they exist only in the predictions file for offline scoring.
"""
import hashlib, json, os, re
import joblib, numpy as np, pandas as pd
import shap

HERE = os.path.dirname(os.path.abspath(__file__))
HIDDEN_COLS = {"true_label", "attack_type", "attack_category", "traffic_type"} # ground-truth labels never exposed to the agent
KNOWLEDGE_DEFAULT = os.path.join(HERE, "knowledge_passages.jsonl")

def result_hash(obj):
    """SHA-256 of a canonical JSON serialisation; stored with every result so tampering is detectable."""
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def resolve_pointer(obj, ptr):
    """Resolve a JSON pointer ('' = whole object, '/a/0/b' = nested value). Raises KeyError/IndexError/ValueError."""
    if ptr in ("", None):
        return obj
    cur = obj
    for part in ptr.lstrip("/").split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur

class ToolError(Exception):
    """Expected, reportable failure (bad arguments, unknown record, nothing found)."""


# Utility functions for cleaning and validating arguments and outputs
# To be used by the tools which returns results containing numpy and Pandas types that are not JSON-serializable by default. (to be able to pass to llm through tools)
def _clean(x, nd=6):
    if isinstance(x, dict):
        return {str(k): _clean(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_clean(v, nd) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return None if (x != x or x in (float("inf"), float("-inf"))) else round(x, nd)
    return x


# calculates the proportion of the most common values in a Pandas Series
def _share(s, k=3):
    vc = s.astype(str).value_counts(normalize=True).head(k)
    return {str(i): round(float(v), 3) for i, v in vc.items()}


# a lightweight JSON-schema-style validator for tool arguments, filling in defaults and normalizing types
def validate_args(schema, args):
    """Minimal JSON-schema-style validation. Returns normalised args (defaults filled)."""
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")

    props = schema["properties"]

    for k in args:
        if k not in props:
            raise ToolError(f"unknown argument '{k}'; allowed: {sorted(props)}")
    for k in schema.get("required", []):
        if k not in args:
            raise ToolError(f"missing required argument '{k}'")
    
    out = {}

    for k, spec in props.items():
        if k in args:
            v = args[k]
        elif "default" in spec:
            v = spec["default"]
        else:
            continue
        t = spec["type"]

        if t == "integer":
            if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()):
                v = int(v)
            if isinstance(v, bool) or not isinstance(v, int):
                raise ToolError(f"'{k}' must be an integer")
            if "minimum" in spec and v < spec["minimum"]:
                raise ToolError(f"'{k}' must be >= {spec['minimum']}")
            if "maximum" in spec and v > spec["maximum"]:
                raise ToolError(f"'{k}' must be <= {spec['maximum']}")

        elif t == "boolean":
            if isinstance(v, str) and v.lower() in ("true", "false"):
                v = v.lower() == "true"
            if not isinstance(v, bool):
                raise ToolError(f"'{k}' must be true or false")

        elif t == "string":
            if not isinstance(v, str) or not v.strip():
                raise ToolError(f"'{k}' must be a non-empty string")
            if "maxLength" in spec and len(v) > spec["maxLength"]:
                raise ToolError(f"'{k}' longer than {spec['maxLength']} characters")
            if "enum" in spec and v not in spec["enum"]:
                raise ToolError(f"'{k}' must be one of {spec['enum']}")

        out[k] = v

    return out


# Knowledge Base
class Knowledge:
    """Small local passage store with TF-IDF retrieval (no neural model, no network)."""

    def __init__(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(f"knowledge file not found: {path}")

        self.passages = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] # convert to a python dictionary
        
        # combine title, tags and text for TF-IDF (converts text into numerical representations)
        from sklearn.feature_extraction.text import TfidfVectorizer
        docs = [f"{p['source_title']} {p.get('tags', '')} {p['text']}" for p in self.passages] 
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.M = self.vec.fit_transform(docs)

    def search(self, query, k=3, min_score=0.05):
        q = self.vec.transform([query])
        sims = (self.M @ q.T).toarray().ravel()
        order = np.argsort(-sims)[:k]
        return [{"passage_id": self.passages[i]["id"], "score": float(sims[i]),
                 "source_title": self.passages[i]["source_title"], "url": self.passages[i]["url"],
                 "text": self.passages[i]["text"]} for i in order if sims[i] >= min_score]


# Core
'''
Arguments:
art_dir	        - Directory containing trained model artifacts
split	        - Dataset split to investigate; defaults to test
knowledge_path	- Optional custom knowledge file path
low_conf	    - Minimum acceptable top prediction score
low_margin	    - Minimum acceptable difference between the top two class scores
'''
class Toolbox:
    def __init__(self, art_dir, split="test", knowledge_path=None, low_conf=0.6, low_margin=0.2):
        self.art_dir = art_dir
        self.split = split
        self.low_conf, self.low_margin = low_conf, low_margin

        # load evaluation data
        pred = pd.read_csv(f"{art_dir}/predictions_{split}.csv") # load predictions for the specified split
        feat = pd.read_csv(f"{art_dir}/features_{split}.csv") # load features for the specified split

        ids = pred[["row_id"] + [c for c in ("uid", "src_ip", "dst_ip") if c in pred]] # create the investigation dataset
        self.table = ids.merge(feat, on="row_id", how="inner") # This table contains the row_id, uid, src_ip, dst_ip, and all the features for each flow in the specified split
        # !!! This table doesn't contain the ground-truth labels (true_label, attack_type, attack_category, traffic_type) as they are never exposed to the agent. They exist only in the predictions file for offline scoring.
        self.by_id = self.table.set_index("row_id", drop=False)

        self.model = joblib.load(f"{art_dir}/detector.joblib") # load the trained Random Forest model
        self.pre, self.rf = self.model.named_steps["pre"], self.model.named_steps["rf"] # preprocessing stage of the model and the Random Forest classifier
        self.classes = [str(c) for c in self.rf.classes_] # obtain model classes learned during the training phase (e.g., benign, attack types)
        
        meta = json.load(open(f"{art_dir}/meta.json"))
        self.num_cols, self.cat_cols = meta["numeric_features"], meta["categorical_features"]

        self.feature_cols = list(self.pre.feature_names_in_) # obtain the feature names used during training (after preprocessing)

        self.ref = json.load(open(f"{art_dir}/benign_reference_stats.json"))

        # compute a unique model id based on the SHA1 hash of the model file
        h = hashlib.sha1()
        with open(f"{art_dir}/detector.joblib", "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        self.model_id = f"rf-{h.hexdigest()[:10]}"

        # Initialize the knowledge base
        self.knowledge = Knowledge(knowledge_path or KNOWLEDGE_DEFAULT)

        self._shap = None # SHAP is only needed when the agent requests an explanation
        
        # Map tool names to their corresponding methods (Register 4 tools for the agent to use)
        self._impl = {
            "run_intrusion_detector": self._detect, 
            "inspect_traffic": self._inspect,
            "explain_prediction": self._explain, 
            "retrieve_security_knowledge": self._retrieve
            }

    # Returns the specifications for each tool, including descriptions and argument schemas (This tells the LLM what tools are available and how to use them)
    @property
    def specs(self):
        rid = {"type": "integer", "description": "row_id of the flow under investigation"}
        return {
            "run_intrusion_detector": {
                "description": "Run the trained intrusion detector (Random Forest on Zeek flow features) on one flow. "
                               "Returns predicted class, per-class scores, margin to the runner-up class, a "
                               "low_confidence flag and the model id.",
                "schema": {"properties": {"row_id": rid}, "required": ["row_id"]}},
            "inspect_traffic": {
                "description": "Retrieve the flow record and compute statistics: observed feature values vs the benign "
                               "reference (training data) and aggregate stats of other pool flows from the same source IP.",
                "schema": {"properties": {"row_id": rid,
                                          "include_context": {"type": "boolean", "default": True,
                                                              "description": "add same-source-IP aggregate statistics"},
                                          "top_k": {"type": "integer", "default": 8, "minimum": 1, "maximum": 16,
                                                    "description": "number of most-deviating features to return"}},
                           "required": ["row_id"]}},
            "explain_prediction": {
                "description": "Local SHAP explanation of the detector for one flow and one target class "
                               "(default: its predicted class). Use target_class to explain a competing class.",
                "schema": {"properties": {"row_id": rid,
                                          "target_class": {"type": "string", "enum": self.classes,
                                                           "description": "class to explain"},
                                          "top_k": {"type": "integer", "default": 8, "minimum": 1, "maximum": 16}},
                           "required": ["row_id"]}},
            "retrieve_security_knowledge": {
                "description": "Search the local collection of security guidance (MITRE ATT&CK, Zeek docs, Nmap docs, "
                               "NIST, RFCs). Returns passages with passage_id, source title and URL. Use short keyword "
                               "queries describing the observed behaviour.",
                "schema": {"properties": {"query": {"type": "string", "maxLength": 200, "description": "keywords"},
                                          "k": {"type": "integer", "default": 3, "minimum": 1, "maximum": 5}},
                           "required": ["query"]}},
        }

    @property
    def tool_names(self):
        return list(self._impl)

    # Tool validations
    def validate(self, name, args):
        if name not in self._impl:
            raise ToolError(f"unknown tool '{name}'; available: {self.tool_names}")

        return validate_args(self.specs[name]["schema"], args)

    # Execute a tool with validated arguments and return the cleaned result (JSON-serializable)
    def execute(self, name, args):
        return _clean(self._impl[name](**args))

    # provides a summary of the current investigation environment.
    def describe(self):
        return {"model_id": self.model_id, "classes": self.classes, "n_features": len(self.feature_cols),
                "pool_size": len(self.table), "thresholds": {"low_conf": self.low_conf, "low_margin": self.low_margin}}

    # evidence ids 
    def evidence_index(self, name, r):
        """Citable observations inside a tool result. `path` is a JSON pointer into the stored result, so every
        evidence id can be resolved back to the exact returned data. Summaries describe only what is at `path`."""
        def f1(x):
            return "n/a" if x is None else f"{x:.1f}"
        if name == "run_intrusion_detector":
            pc = r["predicted_class"]
            return [{"kind": "prediction", "path": "",
                     "summary": f"detector {r['model_id']} predicted {pc} (score {r['class_scores'][pc]:.2f}, margin "
                                f"{r['margin']:.2f} over {r['runner_up']}, low_confidence={r['low_confidence']})"}]
        if name == "inspect_traffic":
            ev = [{"kind": "record", "path": "/record_id",
                   "summary": f"flow record row_id={r['record_id']['row_id']} uid={r['record_id'].get('uid')}"},
                  {"kind": "categorical_values", "path": "/categorical_values",
                   "summary": "observed " + ", ".join(f"{k}={v}" for k, v in r["categorical_values"].items())},
                  {"kind": "benign_comparison", "path": "",
                   "summary": f"{r['n_numeric_features_outside_benign_p01_p99']} of {r['n_numeric_features']} numeric "
                              "features outside the benign p01-p99 range; most deviating: " +
                              ", ".join(f"{x['feature']} (z={f1(x['z_vs_benign'])})" for x in r["most_deviating_numeric_features"][:3])}]
            if "context_same_src_ip" in r:
                c = r["context_same_src_ip"]
                ev.append({"kind": "source_context", "path": "/context_same_src_ip",
                           "summary": f"{c['n_flows']} pool flows from the same src_ip, {c['n_distinct_dst_ports']} distinct dst ports"})
            return ev
        if name == "explain_prediction":
            top = ", ".join(f"{x['feature']} ({x['contribution']:+.3f})" for x in r["top_features"][:3])
            return [{"kind": "explanation", "path": "",
                     "summary": f"SHAP for class {r['target_class']} (score {r['target_class_score']:.2f}); top: {top}"}]
        if name == "retrieve_security_knowledge":
            return [{"kind": "passage", "path": f"/passages/{i}", "summary": f"{p['passage_id']}: {p['source_title']}"}
                    for i, p in enumerate(r["passages"])]
        return []

    # verifies that the row_id exists in the evaluation pool 
    def _row_id(self, row_id):
        if row_id not in self.by_id.index:
            raise ToolError(f"row_id {row_id} not found in the evaluation pool")
        return row_id

    # prepare a single network flow for model inference
    def _X(self, row_id):
        X = self.by_id.loc[[self._row_id(row_id)], self.feature_cols].reset_index(drop=True)
        for c in self.num_cols:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        for c in self.cat_cols:
            X[c] = X[c].astype(str)
        return X

    '''
    Tools
    '''

    '''
    1. Intrusion Detector Tool

    Run the trained intrusion detector on one flow and return the predicted class, 
    per-class scores, margin to the runner-up class, a low_confidence flag and the model id.'''
    def _detect(self, row_id):
        X = self._X(row_id)
        p = self.model.predict_proba(X)[0]
        order = np.argsort(-p)
        top, run = self.classes[order[0]], self.classes[order[1]]
        margin = float(p[order[0]] - p[order[1]]) # A higher margin indicates that the leading class is more separated from its nearest competitor.
        scores = {c: float(v) for c, v in zip(self.classes, p)}
        return {"row_id": row_id, "model_id": self.model_id,
                "model": "RandomForestClassifier on Zeek flow features (no IPs/uid/timestamps)",
                "predicted_class": top, "class_scores": scores, "runner_up": run, "margin": margin,
                "attack_score": 1.0 - scores.get("benign", 0.0),
                "low_confidence": bool(p[order[0]] < self.low_conf or margin < self.low_margin),
                "thresholds": {"min_top_score": self.low_conf, "min_margin": self.low_margin}}

    
    '''
    2. Network flow Inspection Tool

    provides additional context about a network flow
    1. Individual flow analysis against benign reference statistics.
    2. Aggregate analysis of other flows originating from the same source IP.   
    '''
    def _inspect(self, row_id, include_context=True, top_k=8):
        rec = self.by_id.loc[self._row_id(row_id)]

        comp = [] # compare the flow's numeric features against the benign reference statistics (mean, std, p01, p50, p99)

        for f in self.num_cols:
            r = self.ref.get(f) #benign reference statistics for the feature f
            v = rec[f]          # particular flow's value for the feature f
            if r is None or pd.isna(v):
                continue

            # calculate the z-score of the flow's feature value against the benign reference statistics (mean and std)
            sd = r["std"]
            z = (float(v) - r["mean"]) / sd if sd and sd == sd and sd > 0 else None
            
            comp.append({"feature": f, "value": float(v), "benign_median": r["p50"], "benign_p01": r["p01"],
                         "benign_p99": r["p99"], "z_vs_benign": z,
                         "outside_benign_p01_p99": bool(v < r["p01"] or v > r["p99"])})

        n_out = sum(c["outside_benign_p01_p99"] for c in comp)
        comp.sort(key=lambda c: -abs(c["z_vs_benign"] or 0.0)) # rank features by deviation from the benign reference (z-score)

        out = {"record_id": {"row_id": int(row_id), "uid": rec.get("uid"), "src_ip": rec.get("src_ip"),
                             "dst_ip": rec.get("dst_ip")},
               "categorical_values": {c: rec[c] for c in self.cat_cols},
               "n_numeric_features_outside_benign_p01_p99": n_out, "n_numeric_features": len(comp),
               "most_deviating_numeric_features": comp[:top_k]}

        if include_context and "src_ip" in self.table:
            same = self.table[self.table["src_ip"] == rec["src_ip"]] # a traffic pool of flows with the same source IP as the flow under investigation
            out["context_same_src_ip"] = {
                "scope": "flows in the evaluation pool (a sample) with the same src_ip; counts are lower bounds",
                "n_flows": int(len(same)), "n_distinct_dst_ports": int(same["dst_port"].nunique()),
                "n_distinct_dst_ips": int(same["dst_ip"].nunique()),
                "conn_state_share": _share(same["conn_state"]), "service_share": _share(same["service"]),
                "proto_share": _share(same["proto"]),
                "median_duration": same["duration"].median(), "median_src_bytes": same["src_bytes"].median(),
                "median_dst_bytes": same["dst_bytes"].median(), "median_src_pkts": same["src_pkts"].median(),
                "example_row_ids": [int(x) for x in same["row_id"].head(5)]}

        return out

    '''
    3. Prediction Explanation Tool
    provides a local SHAP explanation of the detector for one flow and one target class (default: its predicted class).
    Use target_class to explain a competing class. The explanation is based on the SHAP TreeExplainer, which computes feature contributions in class-probability units.
    '''
    def _explain(self, row_id, target_class=None, top_k=8):

        # prepare the input and get the predicted class and probabilities
        X = self._X(row_id)
        proba = self.model.predict_proba(X)[0]
        pred = self.classes[int(np.argmax(proba))]

        target = target_class or pred # select the target class to explain (default: the predicted class)
        ti = self.classes.index(target) #index of the target class in the model's class list

        if self._shap is None:
                self._shap = shap.TreeExplainer(self.rf)

        Xt = self.pre.transform(X) # transform the input features using the preprocessing pipeline
        sv = self._shap.shap_values(Xt)

        sv = np.asarray(sv[ti]) if isinstance(sv, list) else np.asarray(sv)
        contrib = sv[0, :, ti] if sv.ndim == 3 else sv[0] # contribution of each feature to the target class prediction

        ev = np.ravel(self._shap.expected_value)
        base = float(ev[ti]) if ev.size > 1 else float(ev[0])

        names = [n.split("__", 1)[1] for n in self.pre.get_feature_names_out()] # get the original feature names 
        method = "SHAP TreeExplainer (contributions in class-probability units; base + sum = predicted prob.)"

        contrib = np.asarray(contrib, dtype=float)
        order = np.argsort(-np.abs(contrib))[:top_k]
        top = [{"feature": names[i], "value": X.iloc[0][names[i]],
                "contribution": float(contrib[i]), "effect": "supports" if contrib[i] > 0 else "opposes"}
               for i in order]

        return {"row_id": row_id, "target_class": target, "detector_predicted_class": pred,
                "target_class_score": float(proba[ti]), "method": method, "base_value": base,
                "top_features": top}

    '''
    4. Security Knowledge Retrieval Tool
    searches the local collection of security guidance (MITRE ATT&CK, Zeek docs, Nmap docs, NIST, RFCs). 
    Returns passages with passage_id, source title and URL
    '''
    def _retrieve(self, query, k=3):
        hits = self.knowledge.search(query, k)
        if not hits:
            raise ToolError("no passage matched the query; try different keywords")
        return {"query": query, "retrieval": "TF-IDF (1-2 grams) cosine similarity over local passages",
                "passages": hits}