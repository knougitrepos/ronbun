"""Verify the G1 chain and author declarations as data. No model imports or loads."""

from __future__ import annotations

import re
import subprocess
from importlib import metadata
from pathlib import Path
from zipfile import ZipFile

from .common import (
    BRANCHES,
    CONFIG_SHA,
    ROOT,
    check_sha,
    hex_hash,
    read_json,
    require,
)

SUPPORT = ROOT / "publish/support"
REVIEW = SUPPORT / "survface_btnet_g2_20261225_v1"
PRESEAL = "61c701118f0bf88ce6cff6dc936b65976c4ab0d5db34749845ebdb394a2eec78"
AUTHORITY = "1b4517a0f43f15cd7f59288484b2e3bb07c78c52a944c50e7ed736ba2f5bd203"


def installed() -> dict:
    versions = {}
    for name in (
        "torch",
        "torchvision",
        "Pillow",
        "numpy",
        "scipy",
        "faiss-cpu",
        "pytest",
        "scikit-learn",
        "threadpoolctl",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def repos(cfg: dict) -> dict:
    result = {}
    for which, path in (("ronbun", ROOT), ("facex", Path("F:/FaceX-Zoo"))):

        def git(*args):
            return subprocess.check_output(
                ["git", "--no-optional-locks", "-C", str(path), *args], encoding="utf-8"
            ).strip()

        head = git("rev-parse", "HEAD")
        old = git("rev-parse", "refacto7")
        branch_name = git("branch", "--show-current")
        require(head == old == cfg["source"][which], f"Unexpected base for {which}")
        require(branch_name == cfg["source"]["branch"], f"Unexpected branch for {which}")
        status = git("status", "--short", "--untracked-files=all")
        result[which] = dict(
            head=head,
            refacto7=old,
            branch=branch_name,
            dirty=bool(status),
            status_lines=len(status.splitlines()),
            status_sha256=hex_hash(status.encode()),
        )
    return result


def _g1_chain(cfg: dict) -> tuple[dict, dict, dict, dict]:
    refs, pins = cfg["source"], cfg["sha256"]
    for name in ("g1_report", "roadmap"):
        check_sha(ROOT / "publish" / refs[name], pins[name])
    root = SUPPORT / refs["g1_id"]
    check_sha(root / "summary.json", pins["g1_summary"])
    summary = read_json(root / "summary.json")
    files = {"summary.json": pins["g1_summary"]}
    for key, value in (summary["hashes"] | summary["code"]).items():
        ext = ".py" if key in {"audit", "worker", "sandbox", "contract", "controller"} else ".json"
        files[key + ext] = check_sha(root / (key + ext), value)
    require(len(files) == 15, "G1 receipt inventory")
    cov = summary["coverage"]
    require(
        summary["id"] == refs["g1_id"]
        and summary["decision"] == "PASS"
        and not summary["failures"]
        and cov["passes"] == cov["n"] == 128
        and cov["failures"] == 0
        and max(cov["max_relative_l2"], cov["max_unit_l2"]) <= 1e-6
        and set(summary["counts"].values()) == {128},
        "G1 limited CPU contract",
    )
    source = read_json(root / "source_check.json")
    require(
        source["completed"]
        and source["rights"] == "PASS_LIMITED_G1"
        and source["classifiers_opened"] == 0
        and source["member_count"] == 8
        and source["source"]["release_links_match"]
        and source["source"]["commit"] == refs["author"]
        and source["source"]["zip_sha256"] == pins["author_zip"],
        "G1 release reference",
    )
    original = SUPPORT / "survface_btnet_g1_20261224_v1"
    for name in ("authority.json", "static.json"):
        check_sha(original / name, source["prior"]["original"][name])
    require(read_json(original / "authority.json")["decision"] == source["rights"], "G1 scope")
    iso = read_json(root / "probe.json")["isolation"]
    runtime, policy = iso["runtime"], iso["first_filter"]
    require(
        runtime["cpu_only"]
        and runtime["cuda_build"] is None
        and policy["cuda_visible_devices"] == ""
        and policy["visible_devices"] == ["urandom"]
        and iso["inner"]["net"] != iso["outer"]["net"]
        and policy["denied"]["socket_inet"] == "EPERM"
        and policy["denied"]["write_to_tmp"] == "EROFS",
        "G1 CPU-only evidence",
    )
    scope = dict(
        files=files,
        coverage=cov,
        rights=source["rights"],
        g1_torch=runtime["torch"],
        devices=policy["visible_devices"],
        denied=policy["denied"],
        limits=iso["limits"],
        transfer_to_GPU=False,
    )
    return source, read_json(original / "static.json")["pins"], scope, read_json(root / "host.json")


def _author(cfg: dict, source: dict) -> dict:
    root = SUPPORT / "survface_fr_20261222_v1/BTNet_source.zip"
    check_sha(root, cfg["sha256"]["author_zip"])
    prefix = "BTNet-" + cfg["source"]["author"] + "/"
    evidence, declared = {}, {}
    with ZipFile(root) as z:

        def get(name: str) -> str:
            raw = z.read(prefix + name)
            evidence[name] = hex_hash(raw)
            return raw.decode("utf-8-sig")

        for name, ref in source["source"]["github_verified"].items():
            get(name)
            require(evidence[name] == ref["sha256"], "G1 vs pinned author file")
        evaluator = "eval_survface_1n_multi_reso.py"
        get(evaluator)
        require(evidence[evaluator] == cfg["sha256"]["author_eval"], "Evaluation reference")
        for tag, dataset in [("FT", "surv"), ("Parent", "ms1mv3")]:
            for r in BRANCHES:
                data = get(f"configs/{dataset}_r50_reso{r}.py")
                # Parse literal fields only. Never import or evaluate external Python.
                fields = dict(re.findall(r"(?m)^config\.(\w+)\s*=\s*([^#\r\n]+)", data))
                values = {
                    k: fields[k].strip().strip("'\"")
                    for k in (
                        "num_classes",
                        "num_image",
                        "network",
                        "embedding_size",
                        "num_epoch",
                        "pretrained_path",
                    )
                }
                expected = ("5319", "220890") if tag == "FT" else ("93431", "5179510")
                require(
                    (values["num_classes"], values["num_image"]) == expected
                    and values["network"] == "r50"
                    and values["embedding_size"] == "512",
                    "Model declarations",
                )
                declared[f"{tag}_{r}"] = values
    return dict(
        commit=cfg["source"]["author"],
        sha256=evidence,
        declared=declared,
        actual_training_roster_verified=False,
    )


def evidence(cfg: dict) -> dict:
    check_sha(REVIEW / "01_preseal.json", PRESEAL)
    check_sha(REVIEW / "02_authority.json", AUTHORITY)
    sealed, review = read_json(REVIEW / "01_preseal.json"), read_json(REVIEW / "02_authority.json")
    require(
        sealed["sha256"] == CONFIG_SHA
        and review["preseal_sha256"] == PRESEAL
        and sealed["S"] == cfg["S"]
        and sealed["smoke"] == cfg["smoke"]
        and review["real_faces"] == review["gpu_checkpoint_route"] == "HOLD"
        and review["metadata_and_synthetic"] == "PASS_LIMITED",
        "Authorization boundary",
    )
    src, static, scope, host = _g1_chain(cfg)
    author = _author(cfg, src)
    archives = {}
    for tag in ("Parent", "FT"):
        pin = static[tag]
        path = Path(cfg["roots"]["weights"]) / pin["file"]
        last = host["original_zip_post"][tag]
        require(
            path == Path(last["file"])
            and path.stat().st_size == last["bytes"] == pin["size"]
            and last["sha256"] == src["archives"][tag] == pin["sha256"] == cfg["sha256"][tag],
            "G1 archive linkage",
        )
        check_sha(path, pin["sha256"])
        parts = {}
        # The archive digest binds every byte. Reuse the G1 inner digests, only read the directory.
        with ZipFile(path) as outer:
            names = [f.filename for f in outer.infolist() if not f.is_dir()]
            require(len(names) == len(set(names)) == 20, "Checkpoint inventory")
            for r in BRANCHES:
                branch_pin = pin["branches"][str(r)]
                prefix = "ms1mv3" if tag == "Parent" else "surv"
                member = f"{path.stem}/{prefix}_r50_reso{r}/model.pt"
                match = [f for f in src["members"] if (f["tag"], f["r"]) == (tag, r)]
                require(
                    len(match) == 1
                    and match[0]["member"] == member == branch_pin["member"]
                    and branch_pin["sha256"] == match[0]["sha256"]
                    and match[0]["size"] == outer.getinfo(member).file_size == branch_pin["size"]
                    and match[0]["metadata_matches"]
                    and match[0]["crc"],
                    "Branch identity",
                )
                parts[str(r)] = {k: match[0][k] for k in ("member", "size", "sha256")}
        binding = "\n".join(
            [tag, cfg["source"]["author"], pin["sha256"]]
            + [f"{r},{parts[str(r)]['member']},{parts[str(r)]['sha256']}" for r in BRANCHES]
        )
        archives[tag] = dict(
            path=path.as_posix(),
            sha256=pin["sha256"],
            bytes=pin["size"],
            weights_uid=hex_hash(binding.encode("utf-8")),
            member_digests_from_G1=parts,
        )
    fiqa = Path(cfg["roots"]["fiqa"])
    # L is outside A0. An unavailable file would hold later quality work only.
    observed = fingerprint_fiqa(fiqa, cfg["sha256"]["fiqa"])
    return dict(
        g1=scope,
        author=author,
        archives=archives,
        fiqa=observed,
        preseal_sha256=PRESEAL,
        authority_sha256=AUTHORITY,
        windows_versions=installed(),
        G2_facial_inference="HOLD",
        G2_loader="NO MODEL LOAD",
        G3_authorized=False,
    )


def fingerprint_fiqa(path: Path, expected: str) -> dict:
    from .common import sha

    digest = sha(path) if path.is_file() else None
    return dict(
        path=path.as_posix(),
        observed_sha256=digest,
        expected_sha256=expected,
        file_match=digest == expected,
        deserialized=False,
        quality_values_read=False,
    )
