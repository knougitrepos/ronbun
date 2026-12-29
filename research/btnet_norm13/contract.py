"""Immutable scope, pre-analysis seal and development-only access checks."""

from pathlib import Path
import os, sys
import numpy as np
from research.btnet_d0 import contract as old
from research.btnet_d0.contract import ROOT, BASE, G2, NP, Hold, need, entry, read, pin, sha, dump, now

ID = "btnet_pq_norm_diagnostic_20261229_v1"
SUP = ROOT / "publish/support/btnet_stage13_norm_20261229_v1"
RUN = BASE / ID
CFG = ROOT / "configs/experiments/btnet_norm13_v1.json"
PACKAGE = ROOT / "research/btnet_norm13"
TEST = ROOT / "tests/research/test_btnet_norm13.py"
SEAL = SUP / "04_freeze.json"


def config():
    cfg = read(CFG)
    need(
        cfg["stage"] == 13
        and cfg["run_id"] == ID
        and Path(cfg["output_root"]) == BASE
        and ROOT / cfg["support"] == SUP,
        "location or id",
    )
    need(
        cfg["KEEP_RAW_RESULTS"] is False
        and cfg["family"] == "FT"
        and cfg["profile"] == "PQ64"
        and cfg["device"] == "cpu"
        and cfg["scope"] == ["P", "Gd", "inner_FT_fit"],
        "role, raw or device",
    )
    need(
        cfg["topk"] == [1, 5, 10, 20, 100, 250]
        and cfg["groups"] == [4326, 9419, 7788]
        and cfg["branches"] == [1, 4325, 9419, 7788]
        and cfg["counts"] == {"P": [1251, 51620], "Gd": [3000, 61433], "inner": [496, 21533]}
        and (
            cfg["gallery"],
            cfg["dimensions"],
            cfg["batch"],
            cfg["prefix"],
            cfg["seed"],
            cfg["reps"],
            cfg["ci_family_alpha"],
        )
        == (3000, 512, 256, 512, 8972, 2000, 0.05)
        and cfg["contrasts"] == ["I-H", "C-H"]
        and cfg["anchor"] == ["A", "E", "self"],
        "design",
    )
    return cfg


def python_files():
    return [CFG, TEST, *sorted(PACKAGE.glob("*.py"))]


def plan_files():
    return (
        python_files()
        + [PACKAGE / "HOW_TO_READ.md"]
        + [
            SUP / p
            for p in (
                "00_start.json",
                "01_prior.json",
                "01_authority.json",
                "02_protocol.md",
                "02_plan.json",
                "03_tests.json",
            )
        ]
    )


def environment():
    import faiss, torch, psutil, threadpoolctl

    return dict(
        python=sys.version,
        executable=sys.executable,
        versions=dict(
            numpy=np.__version__,
            torch=str(torch.__version__),
            faiss=faiss.__version__,
            psutil=psutil.__version__,
            threadpoolctl=threadpoolctl.__version__,
        ),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_initialized=torch.cuda.is_initialized(),
    )


def prior(cfg):
    """Pins, sealed metadata and summaries only. The mixed payload has no whole-file read."""
    refs = cfg["d0"]
    for p, k in [
        (old.SUP / "09_final.json", "final"),
        (old.SUP / "04_freeze.json", "freeze"),
        (old.RUN / "run_manifest.json", "run"),
        (old.SUP / "manifest.json", "publication"),
    ]:
        pin(p, refs[k])
    need(
        (old.SUP / "COMPLETED").read_text().strip() == refs["publication"]
        and (old.RUN / "COMPLETED").read_text().strip() == refs["run"],
        "missing D0 seal",
    )
    final = read(old.SUP / "09_final.json")
    plan = read(old.SUP / "04_freeze.json")
    manifest = read(old.RUN / "run_manifest.json")
    need(
        final["program_tests"] == 41
        and final["audit"] == "PASS"
        and final["technical_hypothesis_screen"] == "FAIL"
        and final["CN_QAC_penalty"] == "HOLD"
        and not final["D1_started"]
        and manifest["status"] == "completed"
        and manifest["audit"]["audit"] == "PASS",
        "D0 status",
    )
    for record in plan["code_and_approval"]:
        pin(Path(record["path"]), record)
    for record in read(SUP / "01_prior.json")["anchors"]:
        pin(Path(record["path"]), record)
    auth = read(SUP / "01_authority.json")
    need(
        auth["decision"] == "LOCAL_AGGREGATE_ONLY"
        and not auth["KEEP_RAW_RESULTS"]
        and not auth["approved_next"]
        and auth["external_sharing_forbidden"]
        and auth["legal_or_institutional_clearance"] is False,
        "authority",
    )
    spec = old.reference_sources(old.config())
    need(
        spec == plan["source_spec"]
        and plan["environment"] == environment()
        and not environment()["cuda_initialized"],
        "source lineage or CPU environment",
    )
    baseline = {}
    for f in (
        "checks/01_inputs.json",
        "checks/02_codec.json",
        "checks/06_numeric.json",
        "summary/screen.json",
    ):
        pin(old.RUN / f, manifest["files"][f])
        baseline[Path(f).stem] = read(old.RUN / f)
    need(final["conditions"] == baseline["screen"] and not final["approved_next"], "screen")
    return spec, baseline


def freeze():
    cfg = config()
    need(not RUN.exists() and not SEAL.exists(), "old output")
    plan = read(SUP / "02_plan.json")
    for lab in ["protocol", "cfg", "closed_past", "authorized"]:
        pin(Path(plan[lab]["path"]), plan[lab])
    qa = read(SUP / "03_tests.json")
    need(
        qa["status"] == "PASS"
        and qa["synthetic_only"]
        and qa["passed"] >= 20
        and qa["tested"] == [entry(x) for x in python_files()],
        "tests not tied to code",
    )
    spec, baseline = prior(cfg)
    dump(
        SEAL,
        dict(
            at=now(),
            run_id=ID,
            config=cfg,
            plan=[entry(x) for x in plan_files()],
            spec=spec,
            baseline=baseline,
            environment=environment(),
            new_payload_started=False,
            stage14=False,
        ),
    )
    dump(SUP / "04_pin.json", dict(at=now(), status="SEALED_BEFORE_NEW_PAYLOAD", freeze=entry(SEAL)))
    print("SEALED", sha(SEAL))


def verify(expected):
    need(
        len(expected) == 64 and expected == read(SUP / "04_pin.json")["freeze"]["sha256"],
        "explicit freeze required",
    )
    pin(SEAL, expected)
    frozen = read(SEAL)
    need(
        frozen["run_id"] == ID
        and frozen["config"] == config()
        and [entry(x) for x in plan_files()] == frozen["plan"],
        "plan drift",
    )
    need(
        frozen["environment"] == environment()
        and not frozen["stage14"]
        and (frozen["spec"], frozen["baseline"]) == prior(frozen["config"]),
        "freeze mismatch",
    )
    return frozen


def accepted(path, flags, allowed, target):
    """Approval on F: only. All input opens read-only, outputs below our unique root."""
    p = Path(path)
    if p.drive.upper() != "F:":
        return
    if target in p.parents:
        return
    need(
        p in allowed and not (flags & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND)),
        "access outside FT development inputs",
    )


def guard(spec, target):
    allowed = {Path(k) for k in spec["sources"]}
    allowed.update(Path(v["path"]) for v in spec["metadata"])
    allowed.update([G2 / "COMPLETED", NP / "COMPLETED"])
    used = set()

    def audit(event, args):
        if event in ("socket.connect", "socket.getaddrinfo", "socket.bind", "socket.sendto"):
            raise Hold("no network")
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.path.abspath(os.fsdecode(args[0])))
            accepted(p, args[2], allowed, target)
            if p in allowed:
                used.add(p)

    sys.addaudithook(audit)
    return used


def roles(audit, ft, prior_inputs, cfg):
    need(
        audit == {k: v for k, v in prior_inputs.items() if k != "at"} and audit["counts"] == cfg["counts"],
        "D0 ordinal evidence",
    )
    record = audit["fit_read_each"]
    need(
        not record["whole_mixed_file_read"] and record["runs"] == 171 and record["payload_bytes"] == 44099584,
        "restricted range contract",
    )
    need(
        np.bincount(ft["group"].astype(int), minlength=3).tolist() == cfg["groups"]
        and [int((ft["branch"] == r).sum()) for r in (7, 14, 28, 112)] == cfg["branches"],
        "route denominators",
    )
