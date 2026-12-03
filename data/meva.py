"""MEVA benchmark builder: summarise annotated clips, select dev/test clips by a seeded rule (PROTOCOL_v2 s.1),
write GT JSON in this repo's format, download videos from the public S3 bucket.
   python -m data.meva select --repo MEVA_REPO --out data/meva_split.json
   python -m data.meva gt --repo MEVA_REPO --split data/meva_split.json --out DIR   (GT JSON per clip)
   python -m data.meva fetch --split data/meva_split.json --out DIR                 (videos)"""
import argparse
import json
import random
import urllib.error
import urllib.request
from pathlib import Path

import yaml

FPS = 30.0
ANN = "annotation/DIVA-phase-2/MEVA/kitware"
S3 = "https://mevadata-public-01.s3.amazonaws.com/drops-123-r13"
Loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def clip_seconds(name):
    a, b = name.split(".")[1:3]
    s = lambda x: int(x[:2]) * 3600 + int(x[3:5]) * 60 + int(x[6:8])
    return s(b) - s(a)


_INDEX = {}


def load(repo, name):
    if not _INDEX:  # hour directories do not always match the clip start hour
        _INDEX.update({f.name[:-len(".activities.yml")]: f.parent for f in (Path(repo) / ANN).rglob("*.activities.yml")})
    base = _INDEX[name] / name
    acts = yaml.load(open(f"{base}.activities.yml"), Loader=Loader) or []
    types = {t["types"]["id1"]: max(t["types"]["cset3"], key=t["types"]["cset3"].get)
             for t in (yaml.load(open(f"{base}.types.yml"), Loader=Loader) or []) if "types" in t}
    ev = []
    for a in acts:
        if "act" not in a:
            continue
        a = a["act"]
        f0, f1 = a["timespan"][0]["tsr0"]
        ev.append({"t_start": f0 / FPS, "t_end": f1 / FPS, "action": max(a["act2"], key=a["act2"].get),
                   "objects": sorted({types.get(x["id1"], "unknown") for x in a.get("actors", [])})})
    return sorted(ev, key=lambda e: e["t_start"])


def occupancy(ev, dur):
    """Fraction of the clip covered by the union of activity spans (a lower bound on true occupancy)."""
    iv, cov, end = sorted((e["t_start"], e["t_end"]) for e in ev), 0.0, -1.0
    for a, b in iv:
        if b > end:
            cov += b - max(a, end)
            end = b
    return min(1.0, cov / dur)


def summarise(repo):
    intext = {}
    for line in open(Path(repo) / "metadata/meva-camera-daily-status.txt").read().splitlines()[1:]:
        cam, date, ie = line.split("|")
        intext[(cam, date)] = ie
    names = [l.split()[0] for l in open(Path(repo) / ANN / "list-of-annotated-meva-clips.txt") if l.startswith("20")]
    out = []
    for n in names:
        if not n.endswith(tuple(f"G{i}" for i in range(1000))):
            continue
        ev, dur = load(repo, n), clip_seconds(n)
        cam, site = n.split(".")[-1], n.split(".")[-2]
        out.append({"clip": n, "camera": cam, "site": site, "ext": intext.get((cam, n[:10])) == "ext",
                    "seconds": dur, "instances": len(ev), "occupancy": occupancy(ev, dur)})
    return out


def regime(c):
    if c["occupancy"] <= 0.20 and c["instances"] >= 3:
        return "A"
    if c["occupancy"] >= 0.60 and c["instances"] >= 5:  # >= 5: a 1-instance clip would be trivially solved
        return "C"
    if c["ext"] and 0.20 < c["occupancy"] < 0.60:
        return "B"
    return None


def select(summary, seed=2026, n_dev_cams=6, per_regime={"dev": 2, "test": 4}):
    rng = random.Random(seed)
    cams = sorted({c["camera"] for c in summary})
    rng.shuffle(cams)
    dev_cams = set(cams[:n_dev_cams])
    pool = [c for c in summary if c["seconds"] >= 290 and regime(c)]
    rng.shuffle(pool)
    split = {"seed": seed, "dev_cameras": sorted(dev_cams), "dev": [], "test": []}
    for part in ("dev", "test"):
        used = set()  # every clip of a part from a different camera (scene diversity)
        for r in "ABC":
            n = 0
            for c in pool:
                if regime(c) == r and (c["camera"] in dev_cams) == (part == "dev") and c["camera"] not in used:
                    split[part].append({**c, "regime": r})
                    used.add(c["camera"])
                    n += 1
                    if n == per_regime[part]:
                        break
    return split


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "gt", "fetch"])
    ap.add_argument("--repo")
    ap.add_argument("--split", default="data/meva_split.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "select":
        sp = select(summarise(a.repo))
        Path(a.out or a.split).write_text(json.dumps(sp, indent=1))
        for part in ("dev", "test"):
            print(part, [(c["regime"], c["camera"], c["instances"], round(c["occupancy"], 2)) for c in sp[part]],
                  "instances:", sum(c["instances"] for c in sp[part]))
    else:
        sp = json.loads(Path(a.split).read_text())
        for part in ("dev", "test"):
            out = Path(a.out) / part
            out.mkdir(parents=True, exist_ok=True)
            for c in sp[part]:
                n = c["clip"]
                if a.cmd == "gt":
                    (out / f"{n}.json").write_text(json.dumps({"video": f"{n}.avi", "regime": c["regime"],
                                                               "events": load(a.repo, n)}, indent=1))
                elif not (out / f"{n}.avi").exists():
                    for h in (int(n[11:13]), int(n[11:13]) + 1):  # the bucket folder is sometimes the next hour
                        try:
                            urllib.request.urlretrieve(f"{S3}/{n[:10]}/{h:02d}/{n}.r13.avi", out / f"{n}.avi")
                            break
                        except urllib.error.HTTPError:
                            continue
