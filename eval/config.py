import copy
import yaml


def load(path="configs/default.yaml", overrides=None):
    """overrides: {"gate.ssim.threshold": 0.9, ...}; unknown keys raise (no silent typos)."""
    cfg = yaml.safe_load(open(path))
    return override(cfg, overrides or {})


def override(cfg, overrides):
    cfg = copy.deepcopy(cfg)
    for k, v in overrides.items():
        d = cfg
        *parents, last = k.split(".")
        for p in parents:
            d = d[p]
        if last not in d:
            raise KeyError(k)
        d[last] = v
    return cfg


def parse_set(items):
    return {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in items or [])}
