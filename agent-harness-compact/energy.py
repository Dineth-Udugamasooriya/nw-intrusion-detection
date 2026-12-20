"""
Optional energy indicator for ONE investigation, using CodeCarbon.

What it measures (and what it does not)
  * CodeCarbon in PROCESS mode: the CPU and RAM share of THIS Python process (harness + local tools:
    random forest, SHAP, TF-IDF retrieval, JSON handling), including the time it waits for the LLM API.
  * The numbers are MODELLED, not measured: process mode is a software estimate from CPU time (it does not
    read a per-process hardware counter), and RAM power is modelled from the installed RAM size.
  * NOT included: LLM inference (runs on the provider's hardware), GPU (excluded on purpose: the agent does not
    use it and the GPU is shared), disk, network, cooling, power-supply losses.
  * RAM energy is dominated by a constant floor x elapsed time (so it follows latency, including quota waits);
    cpu_energy_j is the part that reflects the work done. Both are reported.
  * Use it for RELATIVE comparisons on the same machine, never as an absolute footprint.

Off by default: nothing is imported and nothing changes unless --energy is passed to run_investigation.py.
"""
import atexit, glob, logging, os
from contextlib import contextmanager

J_PER_KWH = 3.6e6


class EnergyMeter:
    def __init__(self, enabled=False, country_iso_code="LKA", interval=1):
        self.enabled, self.tasks, self._data, self._stopped = enabled, {}, {}, False
        if not enabled:
            return
        try:
            import codecarbon
            from codecarbon import OfflineEmissionsTracker
        except ImportError:
            raise SystemExit("--energy needs the codecarbon package: pip install codecarbon")
        logging.getLogger("codecarbon").setLevel(logging.ERROR)   # silence the tracker's start-up chatter
        self.version = codecarbon.__version__
        self.country_iso_code, self.interval = country_iso_code, interval
        self._tr = OfflineEmissionsTracker(
            project_name="agent-investigation", country_iso_code=country_iso_code,
            tracking_mode="process",     # only this process (lower-bound estimate), not the whole shared machine
            gpu_ids=[],                  # track no GPU: the agent does not use it, and the GPU is shared
            output_methods=[],           # no CSV or other output files
            measure_power_secs=interval, log_level="error")
        self._tr.start()
        atexit.register(self.close)      # never leave the tracker running if the script exits early

    @contextmanager
    def task(self, name):
        """Measure the code inside `with meter.task("name"):` as a separate task."""
        if not self.enabled:
            yield
            return
        self._tr.start_task(name)
        try:
            yield
        finally:
            self._data[name] = self._tr.stop_task()

    def close(self):
        if self.enabled and not self._stopped:
            self._stopped = True
            try:
                self._tr.stop()
            except Exception:
                pass

    def finish(self):
        """Stop the tracker and return a JSON-serialisable summary (None when disabled)."""
        if not self.enabled:
            return None
        self.close()
        out = {}
        for name, d in self._data.items():
            cpu_j, ram_j = d.cpu_energy * J_PER_KWH, d.ram_energy * J_PER_KWH
            out[name] = {"duration_s": round(d.duration, 3), "energy_j": round(cpu_j + ram_j, 4),
                         "cpu_energy_j": round(cpu_j, 4), "ram_energy_j": round(ram_j, 4),
                         "mean_cpu_power_w": round(cpu_j / d.duration, 4) if d.duration else None,   # energy / time
                         "mean_ram_power_w": round(ram_j / d.duration, 3) if d.duration else None,
                         # GPU energy is never added to energy_j. It should be 0; if not, the GPU was tracked anyway.
                         "gpu_energy_reported_j": round(d.gpu_energy * J_PER_KWH, 4)}
        d = next(iter(self._data.values()), None)
        out["method"] = {
            "tool": "codecarbon", "version": self.version, "tracking_mode": "process", "nature": "modelled",
            "energy_j_is": "cpu_energy + ram_energy of this process (GPU excluded)",
            "measure_power_secs": self.interval, "country_iso_code": self.country_iso_code,
            "rapl_readable": any(os.access(p, os.R_OK) for p in glob.glob("/sys/class/powercap/*/energy_uj")),
            "cpu_model": getattr(d, "cpu_model", None), "cpu_count": getattr(d, "cpu_count", None),
            "ram_total_size_gb": getattr(d, "ram_total_size", None),
            "gpu_tracked": bool(d and (d.gpu_energy or d.gpu_power)),
            "ram_note": "RAM power is modelled with a floor (10 W on x86) whatever the process size, so ram_energy_j is "
                        "about floor x duration and mostly tracks elapsed time; use cpu_energy_j to compare the work done",
            "outside_boundary": ["LLM inference (provider hardware)", "GPU", "disk", "network", "cooling", "PSU losses"],
            "caveat": "process-mode estimate (not a hardware reading), shared machine, indicative only; "
                      "compare configurations on the same machine, do not quote as an absolute footprint"}
        return out