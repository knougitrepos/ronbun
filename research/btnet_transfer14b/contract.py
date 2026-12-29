"""A separate, phase-restricted use of already released development artifacts."""

from __future__ import annotations
from pathlib import Path
import os
import sys
import csv
import subprocess
import shutil

from research.btnet_d0.contract import (
    ROOT,
    PUB,
    BASE,
    NP,
    G2,
    ARCH,
    CONFIG0,
    need,
    entry,
    pin,
    read,
    dump,
    now,
    Hold,
    sha,
)
from research.btnet_norm13.contract import environment
from research.btnet_rank14a import contract as earlier

SUP = PUB / "support/btnet_stage14b_transfer_20261229_v1"
PKG = ROOT / "research/btnet_transfer14b"
CFG = ROOT / "configs/experiments/btnet_transfer14b_v1.json"
TEST = ROOT / "tests/research/test_btnet_transfer14b.py"
RUN = BASE / "btnet_score_transfer14b_20261229_v1"
SEAL = SUP / "04_freeze.json"
LOCK = SUP / "01_locked.json"
MODS = ("Parent", "FT")
SCORES = ("Origin", "ADC", "IP", "Rcos")
METHODS = ("Constant", "Equal-U", "C", "FBCC")
GUARDS = ("empirical", "cluster95")
TARGETS = (1, 5, 10, 20)
COUNTS = {
    "inner": (496, 21533),
    "safety": (320, 10929),
    "validation_u": (248, 12221),
    "validation_k": (1000, 20563),
}
VAL = ("validation_u", "validation_k")
PRIOR = {"Origin": "Origin", "ADC": "PQ64"}
PROFILE = dict(zip(SCORES, ("S_orig", "S_l2adc", "S_ip", "S_rcos"), strict=True))
A = earlier.RUN
SA = earlier.SUP
dev = earlier.dev
PHASES = (
    "ledger",
    "gallery",
    "inner",
    "fit_check",
    "safety",
    "freeze_check",
    "validation_u",
    "validation_k",
    "parity",
    "diagnostic",
)


def prefix(stage, fam):
    role = (
        "Kd" if stage == "validation_k" else ("safety" if stage == "safety" else "fit")
    )
    scope = "validation" if stage in VAL else stage
    return f"private/{scope}_{fam}_{role}_"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def settings():
    pin(LOCK, "e996fdfeea9fcf913a04c321caa7a027f411595080db43386a0c853683db9249")
    for e in read(LOCK)["pins"]:
        pin(Path(e["path"]), e)
    c = read(CFG)
    need(
        Path(c["run"]) == RUN
        and ROOT / c["pkg"] == PKG
        and ROOT / c["support"] == SUP
        and not c["KEEP_RAW_RESULTS"]
        and not c["official"]
        and c["id"] == RUN.name
        and [tuple(c[k]) for k in ("models", "scores", "methods", "guards", "targets")]
        == [MODS, SCORES, METHODS, GUARDS, TARGETS]
        and {k: tuple(v) for k, v in c["sets"].items()} == COUNTS
        and c["replicates"] == 2000,
        "configuration",
    )
    need(
        not sys.flags.optimize
        and sys.version_info[:2] == (3, 11)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "CPU launch",
    )
    return c


def git_checks():
    status = {}
    for path, e in read(SUP / "00_start.json")["states"].items():

        def git(*args):
            return (
                subprocess.check_output(
                    ["git", "--no-optional-locks", "-C", path, *args]
                )
                .decode()
                .strip()
            )

        h = git("rev-parse", "HEAD")
        need(
            h == e["head"]
            and git("branch", "--show-current") == "full_change_v1"
            and not git("status", "--short", "--untracked-files=no"),
            "repository state",
        )
        status[path] = h
    return status


def lineage():
    old = earlier.metadata()
    meta = old["metadata"][:]

    def document(p, e):
        meta.append(pin(p, e))
        return read(p)

    final = document(SA / "09_final.json", read(SUP / "00_start.json")["previous"])
    need(
        final["status"] == "completed"
        and final["audit"] == "PASS"
        and final["primary"]["review14b"] == "CONDITIONAL_GO",
        "14-A",
    )
    a = document(A / "run_manifest.json", final["run_manifest"])
    m = document(SA / "manifest.json", final["manifest"])
    for base, k in [(A, "run_manifest"), (SA, "manifest")]:
        need(
            (base / "COMPLETED").read_text().strip() == final[k]["sha256"],
            "completion digest",
        )
        meta.append(entry(base / "COMPLETED"))
    need(
        a["status"] == m["status"] == "completed"
        and not a["stage14b"]
        and a["gallery"] == 3000,
        "sealed rank comparison",
    )
    for e in m["files"]:
        p = Path(e["path"])
        if p.parent == earlier.PKG and p.suffix == ".py":
            meta.append(pin(p, e))
    nm = read(NP / "run_manifest.json")
    for k in ("allocation.py", "guard.py"):
        meta.append(pin(ROOT / "research/btnet_np" / k, nm["code"][k]))
    nested = "research/btnet_campaign/nested_calibration_v2.py"
    meta.append(pin(ROOT / nested, read(CONFIG0)["source"]["code"][nested]))
    sources = {phase: {} for phase in PHASES}

    def add(phase, p, e):
        spec = dict(bytes=e.get("bytes", e.get("size")), sha256=e["sha256"])
        need(p.stat().st_size == spec["bytes"], "size " + p.name)
        sources[phase][p.as_posix()] = spec

    def npfile(phase, name):
        add(phase, NP / name, nm["files"][name])

    for name, e in old["sources"].items():
        p = Path(name)
        if p.name == "P_raw.npy":
            continue
        phase = (
            "ledger"
            if p.suffix == ".csv" or p.name.startswith("roster_")
            else ("validation_k" if "validation_" in p.name else "gallery")
        )
        add(phase, p, e)
    for role in ["fit", "safety"]:
        name = "development/" + role + ".csv"
        add("ledger", G2 / name, read(G2 / "run_manifest.json")["files"][name])
        npfile("ledger", "private/roster_" + role + ".npz")
    npfile("ledger", "summary/partition.csv")
    npfile("fit_check", "rules/selected.json")
    npfile("freeze_check", "rules/frozen.json")
    npfile("parity", "summary/B_conditions.csv")
    npfile("diagnostic", "summary/A_conditions.csv")
    add("parity", A / "summary/ranks.csv", a["files"]["summary/ranks.csv"])
    hist = {Path(k): v for k, v in read(NP / "checks/source_hashes.json").items()}
    archive = {Path(e["source"]): e for e in read(ARCH / "COPY_MANIFEST.json")["files"]}
    segments = {}
    prior_p = {}
    for fam in MODS:
        files = read(dev(fam) / "extraction_manifest.json")["files"]
        prior_p[fam] = files["P_raw.npy"]
        for stage in ("inner", "safety", "validation_u"):
            for field in ("features", "Origin", "PQ64"):
                npfile(stage, prefix(stage, fam) + field + ".npz")
        for role in ("fit", "safety", "Kd"):
            p = dev(fam) / (role + "_raw.npy")
            e = files[p.name]
            need(e["sha256"] == hist[p] == archive[p]["sha256"], "raw archival lineage")
            cp = ARCH / archive[p]["relative"]
            need(
                ARCH in cp.resolve().parents
                and not cp.samefile(p)
                and cp.stat().st_size == p.stat().st_size == e["bytes"],
                "twins",
            )
            if role == "safety":
                add("safety", p, e)
                continue
            for stage in (
                ["inner", "validation_u"] if role == "fit" else ["validation_k"]
            ):
                segments.setdefault(stage, {})[fam] = dict(
                    src=p.as_posix(), twin=cp.as_posix(), expected=e
                )
    return dict(
        sources=sources,
        segments=segments,
        metadata=meta,
        rights=old["rights"],
        p_lineage=prior_p,
        notes="P metadata only. Gd fixed-code check. No new vectors, full mixed FIQA or official inputs.",
    )


class Gate:
    """Deny network and any F input outside the active phase. Mixed payloads use selected_read only."""

    def __init__(self, spec):
        self.spec = spec
        self.opened = set()
        self.allowed = set()
        self.step = -1
        sys.addaudithook(self.guard)

    def guard(self, event, args):
        if event in (
            "socket.connect",
            "socket.getaddrinfo",
            "socket.bind",
            "socket.sendto",
        ):
            raise Hold("offline")
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if p.drive.upper() != "F:" or RUN in p.parents:
            return
        need(
            p in self.allowed
            and not args[2]
            & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND),
            "outside approved phase " + p.name,
        )
        self.opened.add(p)

    def enter(self, stage):
        self.close()
        self.step += 1
        need(self.step < len(PHASES) and stage == PHASES[self.step], "access order")
        paths = self.spec["sources"][stage]
        self.allowed = set(map(Path, paths))
        for cell in self.spec["segments"].get(stage, {}).values():
            self.allowed.update([Path(cell["src"]), Path(cell["twin"])])
        for p, e in paths.items():
            pin(Path(p), e)

    def close(self):
        need(self.opened == self.allowed, "incomplete prior phase")
        self.opened = set()
        self.allowed = set()


def env():
    from importlib.metadata import version

    x = environment()
    x["scipy"] = version("scipy")
    need(
        x["versions"] == read(SA / "04_freeze.json")["environment"]["versions"]
        and not x["cuda_initialized"],
        "environment",
    )
    return x


def files():
    return [
        entry(p)
        for p in [
            CFG,
            LOCK,
            TEST,
            PKG / "HOW_TO_READ.md",
            SUP / "02_ledger.json",
            SUP / "03_tests.json",
            *sorted(PKG.glob("*.py")),
        ]
    ]


def freeze():
    settings()
    need(
        not RUN.exists()
        and not SEAL.exists()
        and read(SUP / "03_tests.json")["status"] == "PASS",
        "new path and tests",
    )
    spec = lineage()
    compressed = read(SUP / "02_ledger.json")
    need(
        compressed["inputs"] == spec["sources"]["ledger"]
        and compressed["status"] == "PASS",
        "ledger seal",
    )
    free = {d: shutil.disk_usage(d).free for d in ("C:/", "F:/")}
    need(min(free.values()) > 2**30, "free disk")
    dump(
        SEAL,
        dict(
            at=now(),
            files=files(),
            git=git_checks(),
            spec=spec,
            free=free,
            environment=env(),
            score_payload_accessed=False,
            KEEP_RAW_RESULTS=False,
            estimated_output_max_bytes=16777216,
        ),
    )
    print("SEALED", sha(SEAL))


def verify(expected):
    cfg = settings()
    need(not RUN.exists(), "no overwrite")
    pin(SEAL, expected)
    doc = read(SEAL)
    need(
        doc["files"] == files()
        and git_checks() == doc["git"]
        and env() == doc["environment"],
        "version drift",
    )
    for e in doc["spec"]["metadata"]:
        pin(Path(e["path"]), e)
    return cfg, doc["spec"]


if __name__ == "__main__":
    freeze()
