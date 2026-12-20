"""
Resource indicators of THIS Python process for one phase of a run: CPU time and peak memory.
Always on (cheap, no dependencies); used by run_investigation.py for the "setup" and "investigation" phases.

  cpu_time_s    user + system CPU time of the process (all threads) during the phase. Waiting for the LLM API costs
                (almost) no CPU time, so this is the compute the harness and the local tools actually used.
  peak_rss_mb   peak resident memory of the process during the phase. On Linux the kernel's peak counter is reset at
                the start of the phase (/proc/self/clear_refs), so the value is exact for that phase and not the
                lifetime peak of the process. If the reset is not possible the lifetime peak is reported and
                `peak_is` says so.
  rss_start_mb  resident memory when the phase started (what was already loaded).

Scope: only this process. The LLM runs on the provider's hardware, so its memory is outside the boundary, and the
GPU is not used by the agent. Peak RSS includes shared libraries mapped by the process (numpy, scikit-learn, ...).
If the CodeCarbon tracker is on (--energy), its own small memory use is part of the numbers; `energy_tracker_on`
records this so that compared runs use the same setting.
"""
import resource, time
from contextlib import contextmanager


def _status_kb(key):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def _reset_peak():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")           # 5 = reset the peak resident-set-size counter
        return True
    except OSError:
        return False


class ResourceMeter:
    def __init__(self, energy_tracker_on=False):
        self.energy_tracker_on, self.data = energy_tracker_on, {}

    @contextmanager
    def task(self, name):
        exact = _reset_peak()
        cpu0, rss0 = time.process_time(), _status_kb("VmRSS")
        try:
            yield
        finally:
            peak = _status_kb("VmHWM")
            if peak is None:       # no /proc (not Linux): ru_maxrss is in KB on Linux, bytes on macOS
                peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                exact = False
            self.data[name] = {"cpu_time_s": round(time.process_time() - cpu0, 3),
                               "peak_rss_mb": round(peak / 1024, 1),
                               "rss_start_mb": None if rss0 is None else round(rss0 / 1024, 1),
                               "peak_is": "phase peak" if exact else "process lifetime peak (phase reset unavailable)"}

    def summary(self):
        return {**self.data, "method": {"scope": "this Python process only (LLM provider and GPU outside the boundary)",
                                        "cpu_time": "time.process_time() delta (user+system, all threads)",
                                        "peak_rss": "VmHWM after resetting the kernel peak counter at phase start",
                                        "energy_tracker_on": self.energy_tracker_on}}