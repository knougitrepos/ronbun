"""WSL isolated GPU extractor for BTNet official (G/K/U) and dev (P/Gd/Kd/fit/safety) splits.

Reads verified QMUL-SurvFace-v1.zip into memory once (avoids WSL 9P per-file latency),
checks every single image's SHA-256 against G2's pinned CSV ledger, preserves exact
official batch-before-filter ordering (batch_size=200, 112->28->14->7), verifies CPU-vs-GPU
cross-device L2 <= 1e-4 and GPU repeat bit-exactness on the first batch of every branch,
and saves raw FP32 embeddings in source_position order plus exact G/Gd branch accumulation order.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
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
BATCH_SIZE = 200
MAX_RESERVED_PROD = 6 * 1024**3
MEM_FRACTION_PROD = 0.45
RLIMIT_CPU_PROD = 600
WALL_S_PROD = 1800

TARGET_ROLES = {
    "official": [("G", "official/G.csv"), ("K", "official/K.csv"), ("U", "official/U.csv")],
    "dev": [
        ("P", "development/P.csv"),
        ("Gd", "development/Gd.csv"),
        ("Kd", "development/Kd.csv"),
        ("fit", "development/fit.csv"),
        ("safety", "development/safety.csv"),
    ],
}


def _route(w: int, h: int) -> int:
    side = max(w, h)
    return 7 if side <= 7 else 14 if side <= 14 else 28 if side <= 28 else 112


def _decode_one(task: tuple[bytes, str, int, int, int]) -> np.ndarray:
    img_bytes, exp_sha, exp_w, exp_h, exp_r = task
    got_sha = hashlib.sha256(img_bytes).hexdigest()
    if got_sha != exp_sha:
        raise ValueError(f"ZIP member SHA mismatch: got={got_sha} exp={exp_sha}")
    with Image.open(io.BytesIO(img_bytes)) as im:
        im.load()
        if im.format not in ("JPEG", "PNG"):
            raise ValueError(f"Unsupported format: {im.format!r}")
        if im.mode != "RGB":
            raise ValueError(f"Unexpected mode: {im.mode!r}")
        w, h = im.size
        if (w, h) != (exp_w, exp_h):
            raise ValueError(f"Dimension mismatch: {(w, h)} != {(exp_w, exp_h)}")
        r = _route(w, h)
        if r != exp_r:
            raise ValueError(f"Branch mismatch: {r} != {exp_r}")
        resized = im.resize((r, r))
        chw = np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1).astype(np.float32)
    chw = (chw / np.float32(255.0) - np.float32(0.5)) / np.float32(0.5)
    if not (np.isfinite(chw).all() and float(chw.min()) >= -1.0 and float(chw.max()) <= 1.0):
        raise ValueError("Preprocessed tensor non-finite or out of [-1,1]")
    return chw


def _l2_compare_bytes(cpu_raw: bytes, gpu_raw: bytes) -> dict:
    assert len(cpu_raw) == len(gpu_raw) == 2 * 512 * 4
    c = np.frombuffer(cpu_raw, dtype="<f4").reshape(2, 512).astype(np.float64)
    g = np.frombuffer(gpu_raw, dtype="<f4").reshape(2, 512).astype(np.float64)
    rows = []
    for i in range(2):
        nc = float(np.linalg.norm(c[i]))
        ng = float(np.linalg.norm(g[i]))
        rel = float(np.linalg.norm(g[i] - c[i]) / nc)
        uni = float(np.linalg.norm(g[i] / ng - c[i] / nc))
        rows.append({"slot": i, "cpu_norm": nc, "gpu_norm": ng, "relative_l2": rel, "unit_l2": uni})
    return {
        "rows": rows,
        "max_relative_l2": max(r["relative_l2"] for r in rows),
        "max_unit_l2": max(r["unit_l2"] for r in rows),
        "ok": all(math.isfinite(r["relative_l2"]) and r["relative_l2"] <= 1e-4 and r["unit_l2"] <= 1e-4 for r in rows),
    }


def _load_role_csv(csv_path: Path, expected_role: str) -> list[dict]:
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["role"] != expected_role:
                raise ValueError(f"Role mismatch in {csv_path}: expected {expected_role}, got {row['role']}")
            if expected_role in ("G", "K", "U") and int(row["source_position"]) != i:
                raise ValueError(f"Non-contiguous source_position in {csv_path} at {i}")
            rows.append({
                "rel_path": row["relative_path"],
                "sha256": row["sha256"],
                "width": int(row["width"]),
                "height": int(row["height"]),
                "branch": int(row["branch"]),
                "source_position": int(row["source_position"]),
            })
    return rows


def _build_branch_batches(rows: list[dict], batch_size: int = BATCH_SIZE) -> list[tuple[int, int, tuple[int, ...]]]:
    routes = [_route(r["width"], r["height"]) for r in rows]
    for r, row in zip(routes, rows, strict=True):
        if r != row["branch"]:
            raise ValueError(f"Route mismatch with CSV for {row['rel_path']}")
    plan = []
    for br in BRANCHES:
        for start in range(0, len(routes), batch_size):
            members = tuple(i for i in range(start, min(start + batch_size, len(routes))) if routes[i] == br)
            if members:
                plan.append((br, start // batch_size, members))
    visited = sorted(i for _, _, ms in plan for i in ms)
    policy.require(visited == list(range(len(rows))), "Batch plan dropped or duplicated rows")
    return plan


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=("FT", "Parent"), required=True)
    ap.add_argument("--target", choices=("official", "dev"), required=True)
    ap.add_argument("--peer", required=True)
    ap.add_argument("--approval", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--token", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_all = time.monotonic()
    began = policy.kst_now()

    auth_path = policy.CAMPAIGN_SUPPORT_DIR / policy.GATE0_FILENAME
    app_path = policy.CAMPAIGN_SUPPORT_DIR / args.approval
    auth_info = policy.verify_stage_authorization(
        app_path, auth_path, args.stage, expected_token=args.token
    )
    peer = policy.read_json(policy.CAMPAIGN_SUPPORT_DIR / args.peer)
    policy.require(peer.get("ok") is True and peer.get("listed") is False and not peer.get("python_compute"), "Peer gate failed")
    peer_sha = policy.sha_file(policy.CAMPAIGN_SUPPORT_DIR / args.peer)

    out_dir = Path(args.out_dir)
    policy.require(not out_dir.exists(), f"Refusing to overwrite {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=False)

    # 1. Load & verify role CSV rosters
    role_specs = TARGET_ROLES[args.target]
    roles_data: dict[str, list[dict]] = {}
    role_plans: dict[str, list[tuple[int, int, tuple[int, ...]]]] = {}
    role_outputs: dict[str, np.ndarray] = {}
    role_branches: dict[str, np.ndarray] = {}
    role_branch_order: dict[str, list[int]] = {}
    total_expected = 0
    for role, rel_csv in role_specs:
        rows = _load_role_csv(policy.G2_RUN_DIR / rel_csv, role)
        roles_data[role] = rows
        role_plans[role] = _build_branch_batches(rows, BATCH_SIZE)
        role_outputs[role] = np.empty((len(rows), 512), dtype=np.float32)
        role_branches[role] = np.array([x["branch"] for x in rows], dtype=np.int32)
        role_branch_order[role] = []
        total_expected += len(rows)
    print(f"ROSTER_LOADED family={args.family} target={args.target} total_images={total_expected}", flush=True)

    # 2. Load QMUL-SurvFace-v1.zip into memory once and verify full SHA-256
    t_zip0 = time.monotonic()
    zip_bytes = policy.SURVFACE_ZIP_PATH.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    policy.require(zip_sha == policy.SURVFACE_ZIP_SHA256, f"SurvFace ZIP SHA mismatch: {zip_sha}")
    zip_load_s = round(time.monotonic() - t_zip0, 3)
    print(f"ZIP_VERIFIED bytes={len(zip_bytes)} sha={zip_sha[:16]}... load_s={zip_load_s}", flush=True)

    branch_stats: dict[str, dict] = {}
    filled_counts = {role: 0 for role, _ in role_specs}

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for r in BRANCHES:
            # Build ordered batch list for branch r across all roles in this target
            batch_meta: list[tuple[str, tuple[int, ...]]] = []
            for role, _ in role_specs:
                for pr, _bidx, members in role_plans[role]:
                    if pr == r:
                        batch_meta.append((role, members))
            n_branch_imgs = sum(len(ms) for _, ms in batch_meta)
            print(f"BRANCH_START {args.family}_{r} batches={len(batch_meta)} images={n_branch_imgs}", flush=True)

            t_br0 = time.monotonic()
            meta, frame, cpu_audit, binding, x_ref, source = runner.load_real_branch_via_cpu_worker(args.family, r)
            ref_out_holder: list[bytes] = []
            decode_s = 0.0

            def _batch_gen():
                nonlocal decode_s
                # Batch 0: exact G2 2-sample reference for cross-device L2 & GPU repeat verification
                yield 2, x_ref
                for role, members in batch_meta:
                    td0 = time.monotonic()
                    rows = roles_data[role]
                    tasks = [
                        (
                            zf.read("QMUL-SurvFace/" + rows[idx]["rel_path"]),
                            rows[idx]["sha256"],
                            rows[idx]["width"],
                            rows[idx]["height"],
                            r,
                        )
                        for idx in members
                    ]
                    decoded = list(pool.map(_decode_one, tasks))
                    arr = np.ascontiguousarray(np.stack(decoded, axis=0), dtype="<f4")
                    raw_b = arr.tobytes()
                    decode_s += time.monotonic() - td0
                    yield len(members), raw_b

            out_cursor = 0

            def _on_out(bsz: int, out_raw: bytes):
                nonlocal out_cursor
                if out_cursor == 0:
                    ref_out_holder.append(out_raw)
                else:
                    role, members = batch_meta[out_cursor - 1]
                    assert bsz == len(members)
                    emb = np.frombuffer(out_raw, dtype="<f4").reshape(bsz, 512)
                    idxs = np.asarray(members, dtype=np.int64)
                    role_outputs[role][idxs] = emb
                    role_branch_order[role].extend(members)
                    filled_counts[role] += bsz
                out_cursor += 1

            gpu_rec = runner.run_campaign_branch_stream(
                binding=binding,
                frame=frame,
                source=source,
                expected_frame_sha256=meta["frame_sha256"],
                expected_per_key_root=meta["per_key_root"],
                batches_iter=_batch_gen(),
                on_batch_output=_on_out,
                memory_fraction=MEM_FRACTION_PROD,
                max_reserved_bytes=MAX_RESERVED_PROD,
                rlimit_cpu=RLIMIT_CPU_PROD,
                wall_s=WALL_S_PROD,
                max_batch_size=BATCH_SIZE,
                repeat_check_first_batch=True,
            )
            del frame
            if gpu_rec["status"] != "PASS":
                diag = {
                    "family": args.family,
                    "branch": r,
                    "out_cursor": out_cursor,
                    "expected_batches_incl_ref": len(batch_meta) + 1,
                    "failure": gpu_rec.get("failure"),
                    "returncode": gpu_rec.get("returncode"),
                    "resources": gpu_rec.get("resources"),
                    "stderr_tail": (gpu_rec.get("stderr") or "")[-2000:],
                    "watcher_alive": gpu_rec.get("watcher_alive"),
                    "broker_alive": gpu_rec.get("broker_alive"),
                    "gpu_root_empty": gpu_rec.get("gpu_root_empty"),
                    "elapsed_s": round(gpu_rec.get("seconds", 0.0), 3),
                }
                print(f"GPU_FAIL_DIAG {json.dumps(diag, ensure_ascii=False)}", flush=True)
            policy.require(gpu_rec["status"] == "PASS", f"GPU stream failed {args.family}_{r}: {gpu_rec.get('failure')}")
            policy.require(gpu_rec["cpuinfo_hidden_notice"] is True, f"Unexpected stderr {args.family}_{r}: {gpu_rec.get('stderr')}")
            policy.require(gpu_rec["gpu_root_empty"] is True, f"gpu_root dirty {args.family}_{r}")
            policy.require(not gpu_rec["watcher_alive"] and not gpu_rec["broker_alive"], f"thread leak {args.family}_{r}")
            policy.require(out_cursor == len(batch_meta) + 1, f"Batch output count mismatch {args.family}_{r}")

            l2_cmp = _l2_compare_bytes(bytes.fromhex(meta["cpu_raw_hex"]), ref_out_holder[0])
            policy.require(l2_cmp["ok"] is True, f"Cross-device L2 > 1e-4 {args.family}_{r}: {l2_cmp}")

            done = gpu_rec["done"]
            policy.require(done["repeat_exact"] is True, f"repeat_exact False {args.family}_{r}")
            policy.require(done["peak_reserved"] <= MAX_RESERVED_PROD, f"VRAM > 6 GiB {args.family}_{r}")

            branch_stats[str(r)] = {
                "status": "PASS",
                "images": n_branch_imgs,
                "batches_incl_ref": done["total_batches"],
                "cpu_weight_s": round(cpu_audit["elapsed_s"], 3),
                "gpu_total_s": round(gpu_rec["seconds"], 3),
                "gpu_infer_s": round(done["infer_seconds"], 3),
                "gpu_img_per_s": round(done["images_per_s"], 2),
                "decode_hash_s": round(decode_s, 3),
                "stream_wall_s": round(gpu_rec["stream_wall_s"], 3),
                "branch_wall_s": round(time.monotonic() - t_br0, 3),
                "peak_reserved_bytes": done["peak_reserved"],
                "peak_allocated_bytes": done["peak_allocated"],
                "peak_kib": done["peak_kib"],
                "cpu_s": round(done["cpu_s"], 3),
                "verified_keys_pre": done["verified_keys_pre"],
                "verified_keys_post": done["verified_keys_post"],
                "repeat_exact": done["repeat_exact"],
                "max_relative_l2": l2_cmp["max_relative_l2"],
                "max_unit_l2": l2_cmp["max_unit_l2"],
            }
            print(
                f"BRANCH_DONE {args.family}_{r} PASS imgs={n_branch_imgs} "
                f"wall={branch_stats[str(r)]['branch_wall_s']:.1f}s "
                f"decode={decode_s:.1f}s infer={done['infer_seconds']:.1f}s "
                f"vram_mb={done['peak_reserved']/1048576:.1f} "
                f"rel={l2_cmp['max_relative_l2']:.3e} unit={l2_cmp['max_unit_l2']:.3e}",
                flush=True,
            )

    del zip_bytes

    # 3. Validate completeness, finiteness, positive norms, and save arrays
    saved_files = {}
    for role, _ in role_specs:
        expected_n = len(roles_data[role])
        policy.require(filled_counts[role] == expected_n, f"Incomplete role {role}: {filled_counts[role]}/{expected_n}")
        arr = role_outputs[role]
        policy.require(np.isfinite(arr).all(), f"Non-finite embeddings in {role}")
        norms = np.linalg.norm(arr.astype(np.float64), axis=1).astype(np.float32)
        policy.require(np.isfinite(norms).all() and bool((norms > 1e-12).all()), f"Invalid norms in {role}")

        raw_path = out_dir / f"{role}_raw.npy"
        norm_path = out_dir / f"{role}_raw_norm.npy"
        br_path = out_dir / f"{role}_branch.npy"
        np.save(raw_path, arr, allow_pickle=False)
        np.save(norm_path, norms, allow_pickle=False)
        np.save(br_path, role_branches[role], allow_pickle=False)
        for p in (raw_path, norm_path, br_path):
            saved_files[p.name] = {"bytes": p.stat().st_size, "sha256": policy.sha_file(p)}

        if role in ("G", "Gd"):
            ord_arr = np.asarray(role_branch_order[role], dtype=np.int64)
            policy.require(len(ord_arr) == expected_n and len(np.unique(ord_arr)) == expected_n, f"Bad branch order {role}")
            ord_path = out_dir / f"{role}_branch_order.npy"
            np.save(ord_path, ord_arr, allow_pickle=False)
            saved_files[ord_path.name] = {"bytes": ord_path.stat().st_size, "sha256": policy.sha_file(ord_path)}

    elapsed_s = round(time.monotonic() - t_all, 3)
    manifest = {
        "schema": "btnet-campaign.extract.v1",
        "status": "PASS",
        "family": args.family,
        "target": args.target,
        "began_kst": began,
        "ended_kst": policy.kst_now(),
        "elapsed_s": elapsed_s,
        "zip_load_verify_s": zip_load_s,
        "zip_sha256": zip_sha,
        "total_images": total_expected,
        "role_counts": {role: len(roles_data[role]) for role, _ in role_specs},
        "branches": branch_stats,
        "files": saved_files,
        "authorization": auth_info,
        "peer_file": args.peer,
        "peer_sha256": peer_sha,
        "peer": peer,
        "batch_size": BATCH_SIZE,
        "workers": args.workers,
        "command": f"wsl -e /usr/bin/python3.12 -I -B -u /mnt/c/ronbun/research/btnet_campaign/stage2_3_extract.py --family {args.family} --target {args.target} --peer {args.peer} --approval {args.approval} --stage {args.stage} --token <REDACTED> --out-dir {out_dir}",
    }
    m_sha = policy.write_json_exclusive(out_dir / "extraction_manifest.json", manifest)
    print(f"EXTRACT_DONE {args.family}_{args.target} PASS imgs={total_expected} elapsed={elapsed_s}s manifest_sha={m_sha}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
