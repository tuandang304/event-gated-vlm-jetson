"""tegrastats capture + parsing. Energy = sum(VDD_IN mW) * interval; peak RAM = max 'RAM used'.
Without tegrastats (non-Jetson) every value is NaN: never estimated."""
import re
import shutil
import subprocess
import tempfile
import warnings

NAN = float("nan")


def parse(lines, interval_ms):
    ram = [int(m.group(1)) for l in lines if (m := re.search(r"RAM (\d+)/\d+MB", l))]
    pw = [int(m.group(1)) for l in lines if (m := re.search(r"VDD_IN (\d+)mW", l))]
    if not ram or not pw:
        return {"energy_j": NAN, "peak_ram_mb": NAN, "mean_power_w": NAN, "samples": 0}
    return {"energy_j": sum(pw) / 1000 * interval_ms / 1000, "peak_ram_mb": max(ram),
            "mean_power_w": sum(pw) / len(pw) / 1000, "samples": len(pw)}


class Tegrastats:
    def __init__(self, interval_ms=200, enabled=True):
        self.ms = interval_ms
        self.on = enabled and shutil.which("tegrastats") is not None
        if enabled and not self.on:
            warnings.warn("tegrastats not found: energy and peak RAM will be NaN")

    def __enter__(self):
        if self.on:
            self.log = tempfile.NamedTemporaryFile("r", suffix=".tegrastats")
            self.p = subprocess.Popen(["tegrastats", "--interval", str(self.ms), "--logfile", self.log.name],
                                      stdout=subprocess.DEVNULL)
        return self

    def __exit__(self, *a):
        if self.on:
            self.p.terminate()
            self.p.wait()
            self.result = parse(open(self.log.name).read().splitlines(), self.ms)
            self.log.close()
        else:
            self.result = parse([], self.ms)
