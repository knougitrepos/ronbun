"""Validate metadata and pin a minimal read set. Does not retrieve any query score."""

from pathlib import Path
import os
import shutil
import subprocess
import sys

from research.btnet_d0.contract import (
    ROOT,
    PUB,
    BASE,
    OLD,
    NP,
    G5,
    G2,
    ARCH,
    CONFIG0,
    need,
    entry,
    pin,
    read,
    sha,
    now,
    dump,
)
from research.btnet_norm13.contract import environment, SUP as S13, RUN as R13

SUP = PUB / "support/btnet_stage14a_rank_20261229_v1"
PKG = ROOT / "research/btnet_rank14a"
CFG = ROOT / "configs/experiments/btnet_rank14a_v1.json"
TEST = ROOT / "tests/research/test_btnet_rank14a.py"
RUN = BASE / "btnet_kd_rank14a_20261229_v1"
LOCK = SUP / "02_locked.json"
FREEZE = SUP / "04_freeze.json"
MODS = ("Parent", "FT")
D0 = PUB / "support/btnet_d0_cell_error_20261229_v1"


def dev(fam):
    need(fam in MODS, "family")
    return BASE / f"btnet_g5_{fam.lower()}_dev_emb_20261225_v1"


def repos():
    states = read(SUP / "00_start.json")["states"]
    for key, state in states.items():

        def git(*args):
            return subprocess.check_output(
                ["git", "--no-optional-locks", "-C", key, *args], text=True
            ).strip()

        need(
            git("rev-parse", "HEAD") == state["head"]
            and git("branch", "--show-current") == "full_change_v1"
            and git("status", "--short", "--untracked-files=no") == "",
            "repository drift",
        )
    return {k: v["head"] for k, v in states.items()}


def config():
    pin(LOCK, "b4a579197037c31246dd427c5b4c695f663a8961b5b67a83be4c0966bb834620")
    for e in read(LOCK)["pins"]:
        pin(Path(e["path"]), e)
    cfg = read(CFG)
    need(
        Path(cfg["run"]) == RUN
        and cfg["id"] == RUN.name
        and ROOT / cfg["support"] == SUP
        and cfg["KEEP_RAW_RESULTS"] is False
        and not cfg["thresholds"]
        and not cfg["official_test"],
        "scope",
    )
    need(
        not sys.flags.optimize
        and os.getenv("CUDA_VISIBLE_DEVICES", "") == ""
        and sys.version_info[:2] == (3, 11),
        "runtime",
    )
    return cfg


def metadata():
    roles = read(SUP / "01_roles.json")
    refs = {}

    def record(path, h):
        meta = pin(path, h)
        refs[meta["path"]] = meta
        return meta

    def checked(path, h):
        record(path, h)
        return read(path)

    def complete(path, h):
        doc = checked(path / "run_manifest.json", h)
        need(
            doc["status"] == "completed"
            and doc["run_id"] == path.name
            and (path / "COMPLETED").read_text().strip() == h,
            "completion " + path.name,
        )
        record(path / "COMPLETED", sha(path / "COMPLETED"))
        return doc

    for key in ("stage13", "stage13_manifest", "stage6_receipt", "np_report_receipt"):
        e = roles[key]
        record(Path(e["path"]), e)
    prev = read(S13 / "09_final.json")
    need(
        prev["status"] == "completed"
        and prev["audit"] == "PASS"
        and (S13 / "COMPLETED").read_text().strip()
        == prev["manifest_sha256"]
        == roles["stage13_manifest"]["sha256"]
        and prev["run_sha256"] == roles["stage13_run"]["sha256"],
        "stage13",
    )
    complete(R13, prev["run_sha256"])
    f13 = checked(S13 / "04_freeze.json", prev["freeze_sha256"])
    d0 = checked(
        D0 / "manifest.json",
        "fdf5ff2f96e1de227f3c09240626cbadc0e1b2cd7c5fbfd899efadb9e64a2e75",
    )
    for e in f13["plan"] + d0["files"]:
        f = Path(e["path"])
        if (
            f.parent.name in {"btnet_d0", "btnet_norm13"}
            and f.suffix == ".py"
            and f.stem in {"__init__", "contract", "scores", "cells", "diagnose"}
        ):
            record(f, e)
    old = checked(
        CONFIG0, "0f480dedf4c1b02f01711440942b1f86653762b9338229e7d75ff93d5ede7d87"
    )
    src = old["source"]
    auth = checked(
        OLD / "00_gate0_authority_academic_basis.json", src["authority_record"]
    )
    scope = auth["local_security_and_retention_scope"]
    need(
        auth["academic_distribution_basis_confirmed"]
        and auth["researcher_override_approved"]
        and scope["external_sharing_forbidden"]
        and scope["redistribution_forbidden"]
        and BASE in list(map(Path, scope["storage_roots"])),
        "local scope",
    )
    need(
        checked(OLD / "05_g5_g7_receipt.json", src["g57_receipt"])["status"] == "PASS",
        "G5-G7",
    )
    led = complete(G2, src["g2_manifest"])
    npdoc = complete(NP, roles["np"]["sha256"])
    for fname in ("contract.py", "scores.py", "__init__.py"):
        record(ROOT / "research/btnet_np" / fname, npdoc["code"][fname])
    for fname, h in src["code"].items():
        if fname.endswith(("calibration_pq.py", "evaluator.py")):
            record(ROOT / fname, h)
    am = checked(ARCH / "COPY_MANIFEST.json", src["archive_manifest"])
    need(am["status"] == "PASS_ALL_SHA256_VERIFIED", "archive")
    entries = {Path(e["source"]): e for e in am["files"]}
    hist = {
        Path(k): v
        for k, v in checked(
            NP / "checks/source_hashes.json",
            npdoc["files"]["checks/source_hashes.json"],
        ).items()
    }
    sources = {}
    mixed = {}

    def add(path, rec):
        sources[path.as_posix()] = {
            "sha256": rec["sha256"],
            "bytes": rec.get("bytes", rec.get("size")),
        }
        need(
            path.stat().st_size == sources[path.as_posix()]["bytes"],
            "input size " + path.name,
        )

    for role in ("P", "Gd", "Kd"):
        nm = f"development/{role}.csv"
        add(G2 / nm, led["files"][nm])
        if role != "P":
            nm = f"private/roster_{role}.npz"
            add(NP / nm, npdoc["files"][nm])
    for fam in MODS:
        path = dev(fam) / "extraction_manifest.json"
        need(entries[path]["sha256"] == hist[path], "extraction lineage")
        x = checked(path, entries[path])
        need(
            x["family"] == fam
            and x["target"] == "dev"
            and x["status"] == "PASS"
            and [x["role_counts"][k] for k in ("P", "Gd", "Kd")]
            == [51620, 61433, 62545],
            "extraction role",
        )
        for name in (
            "P_raw",
            "Gd_raw",
            "Gd_raw_norm",
            "Gd_branch",
            "Gd_branch_order",
            "Kd_raw",
        ):
            p = dev(fam) / (name + ".npy")
            e = x["files"][p.name]
            need(
                e["sha256"] == entries[p]["sha256"]
                and (name in ("P_raw", "Gd_raw_norm") or hist[p] == e["sha256"]),
                "NP/extraction/backup identity",
            )
            if name == "Kd_raw":
                twin = ARCH / entries[p]["relative"]
                need(
                    ARCH in twin.resolve().parents and not p.samefile(twin),
                    "archive path",
                )
                for one in (p, twin):
                    need(one.stat().st_size == e["bytes"], "mixed size")
                    mixed[one.as_posix()] = dict(
                        expected_historical=e, access="selected-645-runs-only"
                    )
            else:
                add(p, e)
        for kind in ("centroids", "gd_codes"):
            p = G5 / "raw" / fam / f"PQ64_{kind}.npy"
            need(hist[p] == entries[p]["sha256"], "codebook source")
            add(p, entries[p])
        for key in ("features", "Origin", "PQ64"):
            nm = f"private/validation_{fam}_Kd_{key}.npz"
            add(NP / nm, npdoc["files"][nm])
    return dict(
        metadata=list(refs.values()),
        sources=sources,
        mixed=mixed,
        archive_kd={
            fam: (ARCH / entries[dev(fam) / "Kd_raw.npy"]["relative"]).as_posix()
            for fam in MODS
        },
        prior_env=f13["environment"],
        ft_p_digest=f13["baseline"]["02_codec"]["p_code_digest"],
        rights=dict(
            basis=auth["policy_mode"],
            local_only=True,
            ethics=auth["institutional_irb_determination"],
            prior_authority=auth["real_face_authority_confirmed"],
            overlap_unverified=True,
            retention_permission_unverified=True,
        ),
    )


def files():
    return [
        entry(p)
        for p in [
            CFG,
            TEST,
            LOCK,
            SUP / "02_protocol.md",
            SUP / "03_tests.json",
            PKG / "HOW_TO_READ.md",
            *sorted(PKG.glob("*.py")),
        ]
    ]


def freeze():
    cfg = config()
    need(not FREEZE.exists() and not RUN.exists(), "existing work")
    spec = metadata()
    env = environment()
    need(
        env["versions"] == spec["prior_env"]["versions"]
        and not env["cuda_initialized"],
        "versions",
    )
    free = {k: shutil.disk_usage(k).free for k in ("C:/", "F:/")}
    need(
        min(free.values()) > cfg["limits"]["min_free_bytes"]
        and read(SUP / "03_tests.json")["status"] == "PASS",
        "preflight",
    )
    dump(
        FREEZE,
        dict(
            at=now(),
            plan=files(),
            spec=spec,
            repository=repos(),
            environment=env,
            free=free,
            outcome_reads=False,
            raw_saved=False,
            expected_output_under_bytes=8388608,
        ),
    )
    print("FROZEN", sha(FREEZE))


def verify(expected):
    cfg = config()
    pin(FREEZE, expected)
    seal = read(FREEZE)
    need(
        files() == seal["plan"]
        and repos() == seal["repository"]
        and environment() == seal["environment"],
        "seal drift",
    )
    for e in seal["spec"]["metadata"]:
        pin(Path(e["path"]), e)
    return cfg, seal["spec"]


if __name__ == "__main__":
    freeze()
