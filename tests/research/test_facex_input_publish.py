"""Windows atomic-publish failures must retain a verifiable resume boundary."""
import errno
import json
import os
from pathlib import Path

import pytest

from research.experiments import facex_inputs as inputs
from test_facex_review_regressions import stub_extraction


def windows_error(code):
    error = PermissionError(errno.EACCES, "simulated Windows file sharing conflict")
    error.winerror = code
    return error


@pytest.mark.parametrize("code", [5, 32, 33])
def test_transient_replace_keeps_old_progress_until_atomic_success(tmp_path, monkeypatch, code):
    target = tmp_path / "progress.json"
    inputs.write_json(target, {"completed_images": 2})
    original, calls, delays = Path.replace, [], []

    def blocked(source, destination):
        calls.append(source)
        assert json.loads(target.read_text()) == {"completed_images": 2}
        assert json.loads(source.read_text()) == {"completed_images": 4}
        if len(calls) < 3:
            raise windows_error(code)
        return original(source, destination)

    monkeypatch.setattr(Path, "replace", blocked)
    monkeypatch.setattr(inputs.time, "sleep", delays.append)
    inputs.write_json(target, {"completed_images": 4})
    assert json.loads(target.read_text()) == {"completed_images": 4}
    assert len(calls) == 3 and delays == [0.05, 0.1]
    assert not target.with_suffix(".json.tmp").exists()


@pytest.mark.parametrize("error", [PermissionError(errno.EACCES, "permanent permissions"),
                                  OSError(errno.ENOSPC, "disk full"), windows_error(87)])
def test_unrelated_error_is_not_retried_or_destructive(tmp_path, monkeypatch, error):
    target = tmp_path / "progress.json"
    inputs.write_json(target, {"completed_images": 2})
    delays = []

    def fail(*_):
        raise error

    monkeypatch.setattr(Path, "replace", fail)
    monkeypatch.setattr(inputs.time, "sleep", delays.append)
    with pytest.raises(OSError) as raised:
        inputs.write_json(target, {"completed_images": 4})
    assert raised.value is error
    assert delays == []
    assert json.loads(target.read_text()) == {"completed_images": 2}
    assert json.loads(target.with_suffix(".json.tmp").read_text()) == {"completed_images": 4}


def test_exhausted_publish_resumes_from_committed_batch_and_carries_provenance(tmp_path, monkeypatch):
    pop, spec = stub_extraction(tmp_path, monkeypatch)
    root = tmp_path / "outputs"
    original, failures, delays = Path.replace, [], []

    def fail_batch(source, destination):
        if (Path(destination).name == "progress.json"
                and json.loads(source.read_text())["completed_images"] == 4):
            failures.append(source)
            raise windows_error(5)
        return original(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_batch)
        patch.setattr(inputs.time, "sleep", delays.append)
        with pytest.raises(PermissionError):
            inputs.materialize_inputs(tmp_path, pop, spec, "scface", root,
                                      dict(source="raw_norm"), batch_size=2)
    assert len(failures) == 9 and sum(delays) == pytest.approx(4.55)
    assert not list(root.rglob("*.lock"))
    assert not list(root.rglob("COMPLETED"))
    work = next(root.rglob("progress.json")).parent
    progress = json.loads((work / "progress.json").read_text())
    assert progress["completed_images"] == 2
    assert json.loads((work / "progress.json.tmp").read_text())["completed_images"] == 4
    provenance = dict(source_path="explicit interrupted artifact", validated_images=2)
    inputs.write_json(work / "progress.json", {**progress, "resume_provenance": provenance})
    done = inputs.materialize_inputs(tmp_path, pop, spec, "scface", root,
                                     dict(source="raw_norm"), batch_size=3)
    receipts = [json.loads(line) for line in (done / "batch_integrity.jsonl").read_text().splitlines()]
    assert [(r["start"], r["stop"]) for r in receipts] == [(0, 2), (2, 5), (5, 7)]
    manifest, _, *arrays = inputs.read_inputs(done)
    inputs._close_arrays(arrays)
    assert manifest["resume_provenance"] == provenance


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing semantics")
def test_actual_windows_reader_handle_releases_between_retries(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes

    target = tmp_path / "progress.json"
    inputs.write_json(target, {"completed_images": 2})
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE (no FILE_SHARE_DELETE).
    handle = kernel.CreateFileW(str(target), 0x80000000, 3, None, 3, 0x80, None)
    assert handle != wintypes.HANDLE(-1).value, ctypes.get_last_error()
    released = []

    def release(_):
        assert not released
        assert json.loads(target.read_text()) == {"completed_images": 2}
        assert kernel.CloseHandle(handle)
        released.append(True)

    monkeypatch.setattr(inputs.time, "sleep", release)
    try:
        inputs.write_json(target, {"completed_images": 4})
        assert released == [True]
        assert json.loads(target.read_text()) == {"completed_images": 4}
    finally:
        if not released:
            kernel.CloseHandle(handle)
