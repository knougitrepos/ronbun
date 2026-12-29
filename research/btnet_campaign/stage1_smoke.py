"""Gate 1: Sealed active-P 8-image smoke test on BTNet FT (WSL only, test G/K/U access = 0)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

for _dp in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3.12/dist-packages"):
    if _dp not in sys.path and Path(_dp).is_dir():
        sys.path.append(_dp)

import numpy as np
from PIL import Image

REPO_ROOT = Path("/mnt/c/ronbun")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.btnet_campaign import policy, wsl_gpu_runner as runner

BRANCHES = (112, 28, 14, 7)
MAX_RESERVED_SMOKE = 2 * 1024**3
MEM_FRACTION_SMOKE = 0.17
WALL_S_SMOKE = 180
RLIMIT_CPU_SMOKE = 180


def _route(w: int, h: int) -> int:
    side = max(w, h)
    return 7 if side <= 7 else 14 if side <= 14 else 28 if side <= 28 else 112


def _order_key_smoke(rel_path: str) -> str:
    return hashlib.sha256(f"8972,smoke,{rel_path}".encode("utf-8")).hexdigest()


def _decode_preprocess(path: Path, exp_w: int, exp_h: int, exp_branch: int) -> tuple[np.ndarray, str]:
    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    import io
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        fmt = im.format
        policy.require(fmt in ("JPEG", "PNG"), f"Unsupported container {fmt!r}: {path}")
        policy.require(im.mode == "RGB", f"Unexpected mode {im.mode!r}: {path}")
        w, h = im.size
        policy.require((w, h) == (exp_w, exp_h), f"Size mismatch {(w, h)} != {(exp_w, exp_h)}")
        r = _route(w, h)
        policy.require(r == exp_branch, f"Branch mismatch {r} != {exp_branch}")
        resized = im.resize((r, r))
        chw = np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1).astype(np.float32)
    chw = (chw / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
    policy.require(
        chw.shape == (3, exp_branch, exp_branch)
        and np.isfinite(chw).all()
        and float(chw.min()) >= -1.0
        and float(chw.max()) <= 1.0,
        "Preprocessed smoke tensor out of bounds",
    )
    return np.ascontiguousarray(chw, dtype="<f4"), file_sha


def _check_peer(peer_path: Path) -> tuple[dict, str]:
    peer = policy.read_json(peer_path)
    policy.require(peer.get("ok") is True and peer.get("listed") is False, "Peer check failed")
    policy.require(not peer.get("python_compute"), "External python GPU process detected")
    return peer, policy.sha_file(peer_path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--peer", required=True)
    ap.add_argument("--approval", default="01_gate1_smoke_approval.json")
    ap.add_argument("--token", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t_all = time.monotonic()
    began = policy.kst_now()
    auth_path = policy.CAMPAIGN_SUPPORT_DIR / policy.GATE0_FILENAME
    app_path = policy.CAMPAIGN_SUPPORT_DIR / args.approval
    auth_info = policy.verify_stage_authorization(
        app_path, auth_path, "Gate1_P_smoke_FT_8", expected_token=args.token
    )
    peer, peer_sha = _check_peer(policy.CAMPAIGN_SUPPORT_DIR / args.peer)

    # Read ONLY development/P.csv and stages/smoke.json (official G/K/U access = 0)
    smoke_meta = policy.read_json(policy.G2_RUN_DIR / "stages/smoke.json")
    policy.require(smoke_meta["sample_commitment"] == policy.G2_SMOKE_COMMITMENT, "smoke_commitment mismatch")
    selected_keys = smoke_meta["sample_keys"]
    recomputed = hashlib.sha256(json.dumps(selected_keys, sort_keys=True).encode()).hexdigest()
    policy.require(recomputed == policy.G2_SMOKE_COMMITMENT, "recomputed smoke commitment mismatch")

    needed: dict[str, str] = {}
    for r in BRANCHES:
        keys = selected_keys[str(r)]
        policy.require(len(keys) == 2, f"Expected 2 smoke keys for r={r}")
        for k in keys:
            needed[k] = str(r)

    chosen: dict[str, list[dict]] = {str(r): [] for r in BRANCHES}
    p_csv = policy.G2_RUN_DIR / "development/P.csv"
    with p_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["role"] != "P" or row["source_role"] != "P":
                raise ValueError(f"Non-P row in P.csv: {row['uid']}")
            ok = _order_key_smoke(row["relative_path"])
            if ok in needed:
                policy.require(str(row["branch"]) == needed[ok], f"Smoke branch mismatch for {ok}")
                chosen[str(row["branch"])].append({**row, "smoke_key": ok})

    for r in BRANCHES:
        chosen[str(r)].sort(key=lambda x: (x["smoke_key"], x["relative_path"]))
        policy.require(len(chosen[str(r)]) == 2, f"Missing smoke samples for r={r}")

    out_dir = Path(args.out_dir)
    policy.require(not out_dir.exists(), f"Refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    branch_results = {}
    total_images = 0
    seen_shas: set[str] = set()
    try:
        for r in BRANCHES:
            rows = chosen[str(r)]
            tensors = []
            containers = []
            for row in rows:
                img_path = policy.SURVFACE_DISK_DIR / row["relative_path"]
                policy.require(img_path.is_file(), f"Missing smoke image: {img_path}")
                arr, fsha = _decode_preprocess(img_path, int(row["width"]), int(row["height"]), r)
                policy.require(fsha == row["sha256"], f"Smoke file SHA mismatch: {row['relative_path']}")
                policy.require(fsha not in seen_shas, "Duplicate smoke image SHA")
                seen_shas.add(fsha)
                tensors.append(arr)
                containers.append(row["container"])

            batch_bytes = np.ascontiguousarray(np.stack(tensors, axis=0), dtype="<f4").tobytes()
            meta, frame, cpu_audit, binding, _x_ref, source = runner.load_real_branch_via_cpu_worker("FT", r)
            emb_holder: list[bytes] = []

            def _gen():
                yield 2, batch_bytes

            def _on_out(_bsz: int, raw_out: bytes):
                emb_holder.append(raw_out)

            gpu_rec = runner.run_campaign_branch_stream(
                binding=binding,
                frame=frame,
                source=source,
                expected_frame_sha256=meta["frame_sha256"],
                expected_per_key_root=meta["per_key_root"],
                batches_iter=_gen(),
                on_batch_output=_on_out,
                memory_fraction=MEM_FRACTION_SMOKE,
                max_reserved_bytes=MAX_RESERVED_SMOKE,
                rlimit_cpu=RLIMIT_CPU_SMOKE,
                wall_s=WALL_S_SMOKE,
                max_batch_size=2,
                repeat_check_first_batch=False,
            )
            del frame
            policy.require(gpu_rec["status"] == "PASS", f"Smoke GPU fail r={r}: {gpu_rec.get('failure')}")
            policy.require(gpu_rec["cpuinfo_hidden_notice"] is True, f"Unexpected stderr r={r}: {gpu_rec.get('stderr')}")
            policy.require(gpu_rec["gpu_root_empty"] is True, f"gpu_root dirty r={r}")
            policy.require(not gpu_rec["watcher_alive"] and not gpu_rec["broker_alive"], f"thread leak r={r}")
            policy.require(len(emb_holder) == 1 and len(emb_holder[0]) == 2 * 512 * 4, "bad smoke output len")
            out = np.frombuffer(emb_holder[0], dtype="<f4").reshape(2, 512)
            norms = np.linalg.norm(out.astype(np.float64), axis=1)
            policy.require(np.isfinite(out).all() and (norms > 1e-6).all(), f"bad smoke norms r={r}: {norms}")
            policy.require(not np.array_equal(out[0], out[1]), f"degenerate identical smoke outputs r={r}")
            cos01 = float(np.dot(out[0] / norms[0], out[1] / norms[1]))
            done = gpu_rec["done"]
            policy.require(done["peak_reserved"] <= MAX_RESERVED_SMOKE, f"smoke peak_reserved > 2 GiB r={r}")
            policy.require(gpu_rec["seconds"] <= WALL_S_SMOKE, f"smoke wall > 180s r={r}")

            branch_results[str(r)] = {
                "status": "PASS",
                "containers": containers,
                "images": 2,
                "batch_size": 2,
                "passes": 1,
                "warmup": 0,
                "output_shape": [2, 512],
                "output_dtype": "float32",
                "norms": [float(norms[0]), float(norms[1])],
                "cosine_0_1": cos01,
                "verified_keys_pre": done["verified_keys_pre"],
                "verified_keys_post": done["verified_keys_post"],
                "cold_ms": round(done["cold_ms"], 3),
                "synchronized_branch_ms": round(done["synchronized_branch_ms"], 3),
                "images_per_s": round(done["images_per_s"], 2),
                "peak_allocated_bytes": done["peak_allocated"],
                "peak_reserved_bytes": done["peak_reserved"],
                "peak_kib": done["peak_kib"],
                "cpu_elapsed_s": round(cpu_audit["elapsed_s"], 3),
                "gpu_elapsed_s": round(gpu_rec["seconds"], 3),
            }
            total_images += 2
            print(
                f"GATE1_SMOKE FT_{r} PASS cold_ms={done['cold_ms']:.1f} "
                f"sync_ms={done['synchronized_branch_ms']:.1f} "
                f"vram_mb={done['peak_reserved']/1048576:.1f} "
                f"norms=[{norms[0]:.2f},{norms[1]:.2f}] cos01={cos01:.4f}",
                flush=True,
            )

        elapsed = round(time.monotonic() - t_all, 3)
        result = {
            "schema": "btnet-campaign.gate1-smoke.v1",
            "status": "PASS",
            "began_kst": began,
            "ended_kst": policy.kst_now(),
            "elapsed_s": elapsed,
            "model": "FT",
            "source_role": "P",
            "test_gku_access": 0,
            "smoke_commitment": policy.G2_SMOKE_COMMITMENT,
            "total_images": total_images,
            "unique_sha_count": len(seen_shas),
            "branches": branch_results,
            "authorization": auth_info,
            "peer_file": args.peer,
            "peer_sha256": peer_sha,
            "peer": peer,
            "out_dir": str(out_dir),
            "command": f"wsl -e /usr/bin/python3.12 -I -B -u /mnt/c/ronbun/research/btnet_campaign/stage1_smoke.py --peer {args.peer} --approval {args.approval} --token <REDACTED> --out-dir {out_dir}",
            "no_fallback_no_retry": True,
        }
        policy.write_json_exclusive(out_dir / "gate1_smoke_result.json", result)
        rec_path = policy.CAMPAIGN_SUPPORT_DIR / "01_gate1_smoke_result.json"
        sha_out = policy.write_json_exclusive(rec_path, result)
        print(f"GATE1_SMOKE_ALL PASS total_images={total_images} elapsed={elapsed}s sha={sha_out}", flush=True)
        return 0
    except BaseException as exc:
        fail_doc = {
            "schema": "btnet-campaign.gate1-smoke.v1",
            "status": "HOLD_FAILED",
            "began_kst": began,
            "ended_kst": policy.kst_now(),
            "elapsed_s": round(time.monotonic() - t_all, 3),
            "error": repr(exc),
            "branches": branch_results,
            "test_gku_access": 0,
        }
        policy.write_json_exclusive(out_dir / "gate1_smoke_failed.json", fail_doc)
        raise


if __name__ == "__main__":
    sys.exit(main())
