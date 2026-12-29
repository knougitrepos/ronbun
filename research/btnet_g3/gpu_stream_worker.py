"""Isolated GPU streaming inference worker reusing G2's verified non-pickle weight path.

Only launches Linux/WSL isolation when invoked inside WSL. Safe to import on Windows
(Linux-only ``resource`` is imported lazily inside the WSL worker functions).

Production mode is fail-closed behind ``contract.require_g3_production_authorization``.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
SUP_DIR = REPO_ROOT / "publish/support"
PREV_SAFE = SUP_DIR / "survface_btnet_g2_safety_20261225_v1"
PREV_CUDA = SUP_DIR / "survface_btnet_g2_cuda304_20261225_v1"
PREV_FW = SUP_DIR / "survface_btnet_g2_framework_20261225_v1"
PREV_TRANSFER = SUP_DIR / "survface_btnet_g2_transfer_20261225_v1"
FR_SUP = SUP_DIR / "survface_fr_20261222_v1"

GUARD_SHA = "959433558b5eef1506f9ac3909136d02191fc79ebbdfcc16832e210b15e694f4"
BACKBONE_RAW_SHA = "5ba07dee18b12e31ddb89c92373f5ebffc86c8357f7fef5fb56409352cb1f74b"
BACKBONE_FP32_SHA = "fdfffe8f98f9257cbe9cab4be89cf6e174af152f3e5317560a5bc039d8851e2a"
LICENSE_SHA = "75471adf9e6f267f33e0f2d76f87b815ebb867f5d56c3623ee832a9f9a7a6a53"
BOUNDARY_PIN = "08204e71c765450c510749859e51feee0d9d4bb1b1f235f6992ce5e5d168bc9a"
G3_WSL_ROOT = Path("/var/tmp/ronbun_btnet_g3_prep_20261225_v1")
EXPECTED_CPUINFO = "Error in cpuinfo: failed to parse processor information from /proc/cpuinfo\n"
GPU_MAX_RESERVED_BYTES = 6 * 1024**3
GPU_MEMORY_FRACTION = 0.55


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _ck(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _canonical_per_key_root(per_key: dict) -> str:
    return _sha(json.dumps(per_key, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii"))


def _setup_sys_path() -> None:
    for p in (str(PREV_TRANSFER), str(PREV_FW), str(PREV_CUDA), str(PREV_SAFE)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _ensure_g3_wsl_root() -> Path:
    _ck(sys.platform != "win32", "WSL only")
    _ck(os.getuid() == os.getgid() == 1000, "unexpected WSL uid/gid")
    gpu_root = G3_WSL_ROOT / "gpu_root"
    for p in (G3_WSL_ROOT, gpu_root):
        if not p.exists():
            p.mkdir(mode=0o700)
        st = p.lstat()
        _ck(stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode), f"not real dir: {p}")
        _ck(st.st_uid == 1000 and stat.S_IMODE(st.st_mode) == 0o700, f"bad owner/mode: {p}")
    _ck(not list(gpu_root.iterdir()), "g3 gpu_root not empty")
    return gpu_root


def _configure_gpu_box():
    _setup_sys_path()
    _ck(_sha((PREV_CUDA / "boundary.py").read_bytes()) == BOUNDARY_PIN, "boundary pin mismatch")
    import offline
    import boundary
    box = boundary.box
    box.ROOT = box.base.ROOT = G3_WSL_ROOT / "gpu_root"
    if "/gpuenv" not in box.BINDINGS:
        box.BINDINGS.append("/gpuenv")
    box.ALLOWED_MOUNTS.add("/gpuenv")
    orig_bind = box.base.bind

    def with_packages(src, dst, flags=0):
        orig_bind(offline.BASE if src == "/gpuenv" else src, dst, flags)

    box.base.bind = with_packages
    return boundary, box, offline


def _jail_stream(box, s) -> dict:
    import resource

    outer = box.base.split_ns()
    root = box.ROOT
    _ck(root.is_dir() and not root.is_symlink() and root.stat().st_uid == 65534 and not list(root.iterdir()), "gpu mountpoint")
    _ck(all(stat.S_ISFIFO(os.fstat(i).st_mode) for i in range(3)), "pipe only")
    box.base.mount("tmpfs", root, "tmpfs", box.base.SUID | box.base.DEV | box.base.NOEXEC, "size=4m,mode=0755")
    for n in ("app", "dev", "proc", "tmp", "lib64"):
        (root / n).mkdir()
    (root / "lib").symlink_to("usr/lib")
    (root / "lib64/ld-linux-x86-64.so.2").symlink_to(s.LIB + "/ld-linux-x86-64.so.2")
    for f in box.BINDINGS:
        box.base.bind(f, f)

    with zipfile.ZipFile(FR_SUP / "BTNet_source.zip") as z:
        prefix = z.namelist()[0]
        body = z.read(prefix + "backbones/iresnet_multi_reso_distill.py")
        lic = z.read(prefix + "LICENSE")
    _ck(_sha(body) == BACKBONE_RAW_SHA and _sha(lic) == LICENSE_SHA, "backbone/license pin")
    body = body.replace(b"with torch.cuda.amp.autocast(self.fp16):", b"with torch.no_grad():")
    _ck(_sha(body) == BACKBONE_FP32_SHA, "fp32 backbone pin")

    guard_bytes = (PREV_CUDA / "next_checks.py").read_bytes()
    _ck(_sha(guard_bytes) == GUARD_SHA, "next_checks pin")

    app_files = {
        "LICENSE": lic,
        "backbone.py": body,
        "next_checks.py": guard_bytes,
    }
    app_hashes = {}
    for fname, content in app_files.items():
        (root / "app" / fname).write_bytes(content)
        app_hashes[fname] = _sha(content)

    for n, dev in box.DEVICES.items():
        f = "/dev/" + n
        st = os.stat(f)
        _ck(stat.S_ISCHR(st.st_mode) and st.st_rdev == os.makedev(*dev), "device mismatch")
        dst = root / "dev" / n
        dst.touch()
        box.base.mount(f, dst, None, box.base.BIND)
        box.base.mount(None, dst, None, box.base.REMOUNT | box.base.BIND | box.base.RO | box.base.SUID | box.base.NOEXEC)
    box.base.mount("proc", root / "proc", "proc", box.base.RO | box.base.SUID | box.base.DEV | box.base.NOEXEC, "subset=pid")
    box.base.mount(None, root, None, box.base.REMOUNT | box.base.RO | box.base.SUID | box.base.DEV | box.base.NOEXEC)
    os.chroot(root)
    os.chdir("/")
    os.closerange(3, 1048576)
    box.base.drop_caps()
    limits = dict(AS=128 * 1024**4, CPU=600, CORE=0, NOFILE=160, FSIZE=0, NPROC=32, MEMLOCK=64 * 1024**2, RSS=6 * 1024**3)
    for k, v in limits.items():
        res = getattr(resource, "RLIMIT_" + k)
        resource.setrlimit(res, (v, v))
        _ck(resource.getrlimit(res) == (v, v), k)
    tempfile.tempdir = "/tmp"
    sys.path[:] = ["/app", "/gpuenv", "/usr/lib/python3.12", "/usr/lib/python3.12/lib-dynload"]
    inner = box.base.ns_ids()
    _ck(len(outer) == 6 and all(v != inner[k] for k, v in outer.items()), "namespaces")
    return dict(outer=outer, inner=inner, limits=limits, app=app_hashes)


def _read_exact(stream, n: int, max_n: int = 180_000_000) -> bytes:
    _ck(0 < n <= max_n, f"invalid transfer size: {n}")
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.readinto(view[got:])
        if not chunk:
            raise ValueError(f"short pipe transfer: {got}/{n}")
        got += chunk
    return bytes(buf)


def _tensor_raw_bytes(t_mod, tensor) -> bytes:
    cpu_c = tensor.detach().cpu().contiguous()
    nbytes = cpu_c.numel() * cpu_c.element_size()
    if nbytes == 0:
        return b""
    return ct.string_at(cpu_c.data_ptr(), nbytes)


def _same_audit(snap: dict, sealed: dict, level: int) -> bool:
    return (
        snap["threads"] == sealed["threads"]
        and set(snap["threads"].values()) == {level}
        and snap["read_only_mounts"] == sealed["read_only_mounts"]
        and snap["denied"] == sealed["denied"]
        and snap["interfaces"] == ["lo"]
        and snap["uid"] == snap["gid"] == 65534
        and snap["capabilities"] == 0
        and snap["no_new_privs"] is True
        and snap["peak_kib"] <= 6 * 1024**2
    )


def _gpu_stream_child_main(channel: int) -> None:
    import resource

    sys.argv[:] = [sys.argv[0], "driver"]
    boundary, box, _offline = _configure_gpu_box()
    s = boundary.s
    boundary.install(channel)
    env = _jail_stream(box, s)
    box.install_filter(False)
    pre = box.audit(2)
    _ck(sorted(pre["fds"]) == ["0", "1", "2"] and len(pre["threads"]) == 1, "bootstrap leakage")
    s.emit(event="pre", env=env, pre=pre)

    _ck(sys.stdin.buffer.read(1) == b"B", "pre control")
    denial = boundary.deny_test()
    info = box.driver()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        import torch as t
        removed_globals = sorted(repr(item)[:150] for item in t.serialization.get_safe_globals())
        t.serialization.clear_safe_globals()
        _ck(not t.serialization.get_safe_globals(), "unexpected safe globals after clear")
        t.set_num_threads(1)
        t.set_num_interop_threads(1)
        _ck(t.__file__ == "/gpuenv/torch/__init__.py" and t.__version__ == "2.13.0+cu126" and t.version.cuda == "12.6", "torch build")
        _ck(t.cuda.is_available() and t.cuda.device_count() == 1, "CUDA unavailable")
        t.cuda.init()
        t.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION, 0)
        t.cuda.set_device(0)
        boot = t.empty((1,), dtype=t.float32, device="cuda:0")
        t.cuda.synchronize()
        _ck(boot.is_cuda and 0 < t.cuda.memory_reserved() <= GPU_MAX_RESERVED_BYTES, "empty bootstrap")
        del boot
        t.backends.nnpack.set_flags(False)
        dev_name = t.cuda.get_device_name(0)
        dev_cap = t.cuda.get_device_capability(0)
        _ck(dev_name == "NVIDIA GeForce GTX 1080 Ti" and dev_cap == (6, 1), "device mismatch")
        cd = t.backends.cudnn
        _ck(cd.is_available() and cd.version() == 91002, "cudnn version")
        cd.enabled = True
        cd.benchmark = False
        cd.deterministic = True
        t.backends.cuda.matmul.fp32_precision = "ieee"
        cd.conv.fp32_precision = "ieee"
        t.use_deterministic_algorithms(True)
        import next_checks as guard
        from backbone import iresnet50
        removed_globals += sorted(repr(item)[:150] for item in t.serialization.get_safe_globals())
        t.serialization.clear_safe_globals()
        _ck(not t.serialization.get_safe_globals(), "late safe globals after boot imports")
        warn_msgs = [str(a.message)[:450] for a in w]
        _ck(all("Failed to initialize NumPy: No module named 'numpy'" in a for a in warn_msgs), "runtime warning")
        info["framework"] = dict(
            torch=str(t.__version__),
            cuda=t.version.cuda,
            cudnn=cd.version(),
            device=dev_name,
            cap=list(dev_cap),
            det=True,
            tf32=False,
            benchmark=False,
            removed_safe_globals=removed_globals,
            extra_safe_globals=0,
            warnings=warn_msgs,
        )
    s.emit(event="boot", info=info, denials=denial)

    _ck(sys.stdin.buffer.read(1) == b"L", "seal control")
    box.install_filter(True)
    post = box.audit(3)
    s.emit(event="sealed", post=post)

    # Receive bounded control JSON + canonical non-pickle weight frame
    _ck(sys.stdin.buffer.read(1) == b"V", "post control")
    line = sys.stdin.buffer.readline(1048577)
    _ck(0 < len(line) <= 1048576 and line.endswith(b"\n"), "missing/oversized control json")
    ctrl = json.loads(line)
    binding = tuple(ctrl["binding"])
    case = binding[:2]
    r = int(case[1])
    source = dict(ctrl["source"])
    source["binding"] = tuple(source["binding"])
    _ck(case in guard.ORDER, "invalid case")
    _ck(_sha(Path("/app/next_checks.py").read_bytes()) == GUARD_SHA, "app next_checks drift")
    _ck(_sha(Path("/app/backbone.py").read_bytes()) == BACKBONE_FP32_SHA, "app backbone drift")
    _ck(source.get("binding") == binding, "source binding mismatch")
    _ck(_canonical_per_key_root(source["per_key"]) == ctrl["expected_per_key_root"], "source per_key_root mismatch")
    _ck(source.get("frame_sha256") == ctrl["expected_frame_sha256"], "source frame_sha256 mismatch")
    _ck(not t.serialization.get_safe_globals(), "unexpected safe globals pre-load")
    _ck(_same_audit(box.audit(3), post, 3), "pre-load isolation drift")

    frame = _read_exact(sys.stdin.buffer, int(ctrl["total_bytes"]), max_n=180_000_000)

    # Validate canonical non-pickle frame and load strictly onto cuda:0
    model = iresnet50(resolution=r, fp16=False).cpu().eval()
    template = model.state_dict()
    shapes = {k: list(v.shape) for k, v in template.items()}
    spec, data = guard.validate_frame(frame, shapes, binding, source)

    with t.inference_mode():
        incoming = {}
        for k, d in spec.items():
            lo, hi = d["data_offsets"]
            dtype = t.int64 if k.endswith(".num_batches_tracked") else t.float32
            _ck(template[k].dtype == dtype and template[k].device.type == "cpu", "target schema")
            x_t = t.frombuffer(bytearray(data[lo:hi]), dtype=dtype).reshape(shapes[k])
            _ck(bool(t.isfinite(x_t).all()) and _tensor_raw_bytes(t, x_t) == data[lo:hi], "input tensor integrity")
            incoming[k] = x_t
        load_res = model.load_state_dict(incoming, strict=True)
        _ck(not load_res.missing_keys and not load_res.unexpected_keys, "strict copy")
        del incoming, template
        model.eval().to(device="cuda:0")
        t.cuda.synchronize()

        def _check_all_state() -> int:
            t.cuda.synchronize()
            st = model.state_dict()
            _ck(
                set(st) == set(spec)
                and all(
                    v.is_cuda and v.device.index == 0 and list(v.shape) == shapes[k]
                    and v.dtype == (t.int64 if k.endswith(".num_batches_tracked") else t.float32)
                    for k, v in st.items()
                ),
                "device state schema",
            )
            return guard.check_readback(frame, shapes, binding, source, lambda k: _tensor_raw_bytes(t, st[k]))

        pre_verified = _check_all_state()
        _ck(pre_verified == len(spec), "pre-forward readback mismatch")
        s.emit(event="weights_ready", verified_keys=pre_verified, peak_reserved=t.cuda.max_memory_reserved())

        # Streaming batch loop: raw binary protocol avoids JSON overhead for large inference runs.
        total_images = 0
        total_batches = 0
        repeat_exact = None
        infer_seconds = 0.0
        while True:
            hdr = _read_exact(sys.stdin.buffer, 4, max_n=4)
            bsz = struct.unpack("<I", hdr)[0]
            if bsz == 0:
                break
            _ck(1 <= bsz <= 200, f"invalid stream batch size: {bsz}")
            in_nbytes = bsz * 3 * r * r * 4
            in_raw = _read_exact(sys.stdin.buffer, in_nbytes, max_n=64_000_000)
            x_cpu = t.frombuffer(bytearray(in_raw), dtype=t.float32).reshape(bsz, 3, r, r)
            _ck(
                bool(t.isfinite(x_cpu).all())
                and x_cpu.min().item() >= -1.0
                and x_cpu.max().item() <= 1.0,
                "stream input bounds",
            )
            x_gpu = x_cpu.to("cuda:0", non_blocking=False)
            del x_cpu, in_raw
            t.cuda.synchronize()
            t0 = time.monotonic()
            out = model(x_gpu)[0]
            t.cuda.synchronize()
            infer_seconds += time.monotonic() - t0
            _ck(out.is_cuda and out.dtype == t.float32 and tuple(out.shape) == (bsz, 512), "output schema")
            out_bytes = _tensor_raw_bytes(t, out)
            out_cpu = t.frombuffer(bytearray(out_bytes), dtype=t.float32).reshape(bsz, 512)
            norms = t.linalg.vector_norm(out_cpu, dim=1)
            _ck(bool(t.isfinite(out_cpu).all()) and bool((norms > 0).all()), "output finite/nonzero")
            if total_batches == 0:
                out2 = model(x_gpu)[0]
                t.cuda.synchronize()
                out2_bytes = _tensor_raw_bytes(t, out2)
                _ck(out2_bytes == out_bytes, "first batch GPU repeat mismatch")
                repeat_exact = True
                del out2, out2_bytes
            del x_gpu, out, out_cpu, norms
            _ck(sys.stdout.buffer.write(out_bytes) == len(out_bytes), "short embedding stdout write")
            sys.stdout.buffer.flush()
            total_images += bsz
            total_batches += 1

        _ck(sys.stdin.buffer.read(1) == b"", "trailing bytes after zero sentinel")
        post_verified = _check_all_state()
        _ck(post_verified == pre_verified == len(spec), "post-forward readback mismatch")
        peak_res = t.cuda.max_memory_reserved()
        peak_alloc = t.cuda.max_memory_allocated()
        _ck(peak_res <= GPU_MAX_RESERVED_BYTES, f"gpu reserved exceeded 6 GiB: {peak_res}")
        _ck(t.are_deterministic_algorithms_enabled(), "determinism off")
        _ck(t.backends.cudnn.version() == 91002 and t.backends.cudnn.enabled, "cudnn version")
        _ck(not t.backends.cudnn.benchmark and t.backends.cudnn.deterministic, "cudnn policy")
        _ck(t.backends.cuda.matmul.fp32_precision == t.backends.cudnn.conv.fp32_precision == "ieee", "fp32 ieee")
        _ck(not t.serialization.get_safe_globals(), "unexpected safe globals post")
        end_snap = box.audit(3)
        _ck(_same_audit(end_snap, post, 3), "post-forward isolation drift")
        del frame, model

    s.emit(
        event="done",
        total_images=total_images,
        total_batches=total_batches,
        repeat_exact=repeat_exact,
        verified_keys_pre=pre_verified,
        verified_keys_post=post_verified,
        infer_seconds=infer_seconds,
        images_per_s=(total_images / infer_seconds) if infer_seconds > 0 else 0.0,
        peak_reserved=peak_res,
        peak_allocated=peak_alloc,
        cpu_s=sum(resource.getrusage(resource.RUSAGE_SELF)[:2]),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        end_audit=end_snap,
    )


def run_branch_stream(
    *,
    mode: str,
    binding: tuple,
    frame: bytes,
    source: dict,
    expected_frame_sha256: str,
    expected_per_key_root: str,
    batches_iter: Iterator[tuple[int, bytes]],
    on_batch_output: Callable[[int, bytes], None] | None = None,
    approval_path: Path | None = None,
    authority_path: Path | None = None,
    approval_token: str | None = None,
    wall_s: int = 1800,
) -> dict[str, Any]:
    """Supervisor launching an isolated GPU streaming worker for one BTNet branch."""
    import socket

    _ck(sys.platform != "win32", "run_branch_stream must run in WSL")
    _ck(mode in ("synthetic", "production"), f"invalid mode: {mode}")
    if mode == "production":
        from .contract import require_g3_production_authorization

        _ck(approval_path is not None and authority_path is not None, "production requires approval_path and authority_path")
        require_g3_production_authorization(approval_path, authority_path, expected_token=approval_token)
    else:
        _ck(binding[2] == "SYNTHETIC_ONLY_NO_ARCHIVE", "synthetic mode requires synthetic binding")

    gpu_root = _ensure_g3_wsl_root()
    boundary, box, _offline = _configure_gpu_box()
    s = boundary.s
    guard_sup = boundary.guard
    import transfer_policy as tp

    driver_ref = tp.read_json(PREV_SAFE / "04a_driver_01.json")
    case = binding[:2]
    r = int(case[1])

    a, b = socket.socketpair()
    env = s.env(True)
    p = subprocess.Popen(
        [sys.executable, "-I", "-B", "-S", "-u", str(Path(__file__).resolve()), "inner", str(b.fileno())],
        cwd="/",
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(b.fileno(),),
        start_new_session=True,
    )
    b.close()
    t0 = time.monotonic()
    rec: dict[str, Any] = {
        "mode": mode,
        "case": list(case),
        "launch_pid": p.pid,
        "status": "HOLD",
        "metadata_guard": {"permitting": False, "requests": [], "granted": []},
        "resources": {"samples": 0},
    }
    halt = threading.Event()
    lock = threading.Event()
    watcher = threading.Thread(target=guard_sup.watch, args=(p, rec["resources"], halt, wall_s), daemon=True)
    watcher.start()
    broker = None
    try:
        fd = boundary.listener(a)
        a.close()
        broker = threading.Thread(target=boundary.supervise, args=(fd, p.pid, rec["metadata_guard"], lock), daemon=True)
        broker.start()

        pre_ev = guard_sup.event(p, "pre")
        guard_sup.gpu_check(pre_ev["pre"], 2)
        _ck(len(pre_ev["env"]["inner"]) == 6 and all(pre_ev["env"]["outer"][k] != v for k, v in pre_ev["env"]["inner"].items()), "ns")
        mounts = dict(pre_ev["pre"]["read_only_mounts"])
        _ck({"ro", "nosuid", "nodev"} <= set(mounts.pop("/gpuenv").split(",")), "gpuenv mount")
        _ck(set(mounts.pop(boundary.EXTRA).split(",")) >= {"ro", "nosuid", "nodev"} and boundary.digest(boundary.EXTRA) == boundary.EXTRA_SHA, "EXTRA mount")
        _ck(set(mounts.pop(boundary.CUBIN).split(",")) >= {"ro", "nosuid", "nodev"} and boundary.digest(boundary.CUBIN) == boundary.CUBIN_SHA, "CUBIN mount")
        _ck(mounts == driver_ref["process"]["isolation"]["first"]["read_only_mounts"], "immutable RO mounts")
        _ck(pre_ev["env"]["app"] == {
            "LICENSE": LICENSE_SHA,
            "backbone.py": BACKBONE_FP32_SHA,
            "next_checks.py": GUARD_SHA,
        }, "app hash pin")

        rec["metadata_guard"]["permitting"] = True
        guard_sup.send(p, b"B")
        bev = guard_sup.event(p, "boot")
        rec["metadata_guard"]["permitting"] = False
        _ck(bev["denials"] == 3 and [x["action"] for x in rec["metadata_guard"]["requests"][:3]] == ["deny"] * 3, "deny test")
        _ck(rec["metadata_guard"]["granted"] and "error" not in rec["metadata_guard"], "metadata guard")
        _ck(bev["info"]["capability"] == [6, 1] and bev["info"]["name"] == "NVIDIA GeForce GTX 1080 Ti", "device id")
        _ck(bev["info"]["framework"]["cudnn"] == 91002 and bev["info"]["framework"]["torch"] == "2.13.0+cu126", "framework")

        lock.set()
        broker.join(2)
        _ck(not broker.is_alive() and "error" not in rec["metadata_guard"], "broker close")
        rec["metadata_guard_closed_before_seal"] = True

        guard_sup.send(p, b"L")
        post = guard_sup.event(p, "sealed")["post"]
        guard_sup.gpu_check(post, 3)

        # Send control JSON + verified canonical weight frame via untouched next_checks.relay
        ctrl_msg = {
            "binding": list(binding),
            "source": {
                "binding": list(source["binding"]),
                "frame_sha256": source["frame_sha256"],
                "input_sha256": source["input_sha256"],
                "per_key": dict(source["per_key"]),
            },
            "total_bytes": len(frame),
            "expected_frame_sha256": expected_frame_sha256,
            "expected_per_key_root": expected_per_key_root,
        }
        guard_sup.send(p, b"V")
        guard_sup.send(p, (json.dumps(ctrl_msg, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii"))
        nc = tp.load_next_checks()
        ref_shapes = {k: v["shape"] for k, v in json.loads(frame[8:8 + int.from_bytes(frame[:8], "little")]).items()}
        nc.relay(p.stdin, frame, ref_shapes, binding, source)

        wr = guard_sup.event(p, "weights_ready")
        rec["weights_ready"] = wr

        stream_start = time.monotonic()
        total_images = 0
        total_batches = 0
        for bsz, in_raw in batches_iter:
            _ck(1 <= bsz <= 200 and len(in_raw) == bsz * 3 * r * r * 4, "caller batch shape mismatch")
            guard_sup.send(p, struct.pack("<I", bsz))
            guard_sup.send(p, in_raw)
            out_raw = _read_exact(p.stdout, bsz * 512 * 4, max_n=2_000_000)
            if on_batch_output is not None:
                on_batch_output(bsz, out_raw)
            total_images += bsz
            total_batches += 1

        guard_sup.send(p, struct.pack("<I", 0))
        p.stdin.close()
        stream_wall_s = time.monotonic() - stream_start

        done_ev = guard_sup.event(p, "done")
        guard_sup.gpu_check(done_ev["end_audit"], 3)
        _ck(done_ev["total_images"] == total_images and done_ev["total_batches"] == total_batches, "count mismatch")
        _ck(done_ev["verified_keys_pre"] == done_ev["verified_keys_post"], "readback drift")
        _ck(done_ev["repeat_exact"] is True or total_batches == 0, "repeat_exact failed")
        _ck(p.wait(timeout=30) == 0 and p.stdout.read(1) == b"", "worker exit")

        rec.update({
            "done": done_ev,
            "stream_wall_s": stream_wall_s,
            "stream_wall_img_per_s": (total_images / stream_wall_s) if stream_wall_s > 0 else 0.0,
            "status": "PASS",
        })
    except BaseException as exc:
        rec["failure"] = repr(exc)
    finally:
        rec["metadata_guard"]["permitting"] = False
        lock.set()
        halt.set()
        if p.poll() is None:
            try:
                p.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        try:
            a.close()
        except OSError:
            pass
        guard_sup.stop(p)
        watcher.join(3)
        if broker:
            broker.join(3)
        rec["returncode"] = p.returncode
        rec["stderr"] = p.stderr.read(8192).decode("utf-8", errors="replace")
        for h in (p.stdin, p.stdout, p.stderr):
            try:
                h.close()
            except BrokenPipeError:
                pass
        rec["watcher_alive"] = watcher.is_alive()
        rec["broker_alive"] = bool(broker and broker.is_alive())
        rec["seconds"] = time.monotonic() - t0
    rec["cpuinfo_hidden_notice"] = rec["stderr"] == EXPECTED_CPUINFO
    rec["gpu_root_empty"] = not list(gpu_root.iterdir())
    return rec


if __name__ == "__main__":
    _ck(len(sys.argv) == 3 and sys.argv[1] == "inner", "direct launch forbidden")
    _gpu_stream_child_main(int(sys.argv[2]))
