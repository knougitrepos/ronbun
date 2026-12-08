import csv
from io import BytesIO
import json
import tarfile

import cv2
import numpy as np
import pandas as pd
import pytest

from research.datasets import pair_arc112 as arc
from research.runtime.hashing import sha256_file


def test_similarity_recovers_rotation_scale_and_translation():
    angle = 0.32
    rotation_scale = 0.7 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    translation = np.array([12.2, -8.5])
    source = (arc.TEMPLATE - translation) @ np.linalg.inv(rotation_scale).T
    matrix = arc.similarity_matrix(source)
    np.testing.assert_allclose(matrix, np.column_stack((rotation_scale, translation)), rtol=0, atol=1e-12)
    np.testing.assert_allclose(source @ matrix[:, :2].T + matrix[:, 2], arc.TEMPLATE, rtol=0, atol=1e-12)
    mirrored = arc.TEMPLATE * [-1, 1]
    assert np.linalg.det(arc.similarity_matrix(mirrored)[:, :2]) > 0
    with pytest.raises(ValueError, match="Degenerate landmarks"):
        arc.similarity_matrix(np.ones((5, 2)))
    with pytest.raises(ValueError, match="five finite"):
        arc.similarity_matrix(np.full((5, 2), np.nan))


def test_lfw_landmarks_use_center144_bgr_and_original_coordinates():
    torch = pytest.importorskip("torch")
    from research.datasets.pfld106 import lfw_five_points

    class PFLDStub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(1))

        def forward(self, batch):
            bgr = torch.tensor([64, 128, 255]).reshape(1, 3, 1, 1) / 255
            torch.testing.assert_close(batch, bgr.expand(1, 3, 112, 112))
            return None, torch.arange(212, dtype=torch.float32).reshape(1, 212) / 212

    image = np.zeros((250, 250, 3), dtype=np.uint8)
    image[53:197, 53:197] = [64, 128, 255]
    landmarks = lfw_five_points(PFLDStub(), [image])
    expected = np.arange(212, dtype=np.float32).reshape(106, 2)[[104, 105, 54, 84, 90]] / 212
    np.testing.assert_allclose(landmarks[0], expected * 144 + 53, rtol=0, atol=1e-5)


@pytest.fixture
def tiny_rfw(tmp_path, monkeypatch):
    original = tmp_path / "RFW/protocols/shared_v1"
    original.mkdir(parents=True)
    pairs_file = original / "pair_protocol.csv"
    pairs_file.write_text("official pairs fixture\n", encoding="utf-8")
    rows = []
    for i in (1, 2):
        member = f"test/data/African/person/person_{i:04d}.jpg"
        rows.append(dict(image_id=f"image-{i}", identity_id="person", rfw_group="African", protocol_index=f"00{i}",
                         image_path=f"tar://{arc.RFW_ARCHIVE}#{member}", archive_member=member))
    pairs = pd.DataFrame({"group": ["African"], "left_image_id": ["image-1"], "right_image_id": ["image-2"]})
    manifest = original / "image_manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raw_archive = tmp_path / arc.RFW_ARCHIVE
    raw_archive.parent.mkdir(parents=True)
    with tarfile.open(raw_archive, "w:gz") as tar:
        # The physical order is deliberately different from official manifest order.
        for i, row in enumerate(reversed(rows), 1):
            pixels = np.random.default_rng(i).integers(0, 256, (400, 400, 3), dtype=np.uint8)
            ok, jpeg = cv2.imencode(".jpg", pixels)
            assert ok
            member = tarfile.TarInfo(row["archive_member"])
            member.size = len(jpeg)
            tar.addfile(member, BytesIO(jpeg.tobytes()))
    monkeypatch.setattr(arc, "RFW_ARCHIVE_SHA256", sha256_file(raw_archive))
    plan = arc.SourcePlan(
        "rfw", tmp_path.resolve(), list(rows[0]), rows, [arc._output_name("rfw", row) for row in rows],
        arc._snapshot(original), pairs_file, pairs, {row["image_id"]: arc.TEMPLATE * 2 for row in rows},
    )
    monkeypatch.setattr(arc, "_pair_table", lambda *args: pairs)
    monkeypatch.setattr(arc, "_load_source", lambda *args: plan)
    return plan


def test_bundle_preserves_manifest_and_hashes_and_reuses_output(tiny_rfw):
    plan = tiny_rfw
    output = arc.prepare("rfw", plan.root)
    report = json.loads((output / "report.json").read_bytes())
    assert report["status"] == "completed"
    assert report["validation"]["verified_images"] == report["validation"]["source_sha256_matches"] == 2
    assert report["validation"]["pair_endpoint_matches"] == 2
    assert report["validation"]["aligned_eye_distance_px"]["median"] == pytest.approx(35.237739)
    assert arc._snapshot(plan.pairs_file.parent) == plan.hashes
    assert (output / "COMPLETED").read_text().strip() == sha256_file(output / "report.json")
    columns, aligned = arc._read_manifest(output / "image_manifest.csv")
    assert columns == plan.columns
    assert [dict(row, image_path=old["image_path"]) for row, old in zip(aligned, plan.rows)] == plan.rows
    records = [json.loads(line) for line in (output / "alignment_manifest.jsonl").read_text().splitlines()]
    assert [r["image_id"] for r in records] == [row["image_id"] for row in plan.rows]
    for row, record in zip(aligned, records, strict=True):
        png = plan.root / row["image_path"]
        assert png.is_relative_to(output) and png.read_bytes().startswith(arc.PNG_SIGNATURE)
        assert sha256_file(png) == record["output_sha256"]
    stamp = (output / "report.json").stat().st_mtime_ns
    assert arc.prepare("rfw", plan.root) == output
    assert (output / "report.json").stat().st_mtime_ns == stamp


@pytest.mark.parametrize("target, message", [
    ("manifest", "changes fields, order"), ("raw_digest", "Original image.*SHA-256 mismatch"),
    ("png", "PNG format or SHA-256 mismatch"), ("pairs", "Aligned pair mapping differs"),
])
def test_verification_rejects_mismatched_sources_and_outputs(tiny_rfw, monkeypatch, target, message):
    plan = tiny_rfw
    output = arc.prepare("rfw", plan.root)
    if target == "manifest":
        manifest = output / "image_manifest.csv"
        manifest.write_text(manifest.read_text().replace("001", "009", 1), encoding="utf-8")
    elif target == "raw_digest":
        ledger = output / "alignment_manifest.jsonl"
        entries = [json.loads(line) for line in ledger.read_text().splitlines()]
        entries[0]["source_sha256"] = "0" * 64
        ledger.write_text("\n".join(json.dumps(r) for r in entries) + "\n", encoding="utf-8")
    elif target == "png":
        (output / plan.output_names[0]).write_bytes(b"tampered")
    else:
        monkeypatch.setattr(arc, "_pair_table", lambda *args: plan.pairs.assign(left_image_id="another"))
    with pytest.raises(ValueError, match=message):
        arc._validate_pixels(plan, output)
    with pytest.raises(ValueError):
        arc.prepare("rfw", plan.root)


def test_incomplete_alignment_is_never_published(tiny_rfw, monkeypatch):
    plan = tiny_rfw

    def fail(*args):
        raise ValueError("synthetic validation failure")

    monkeypatch.setattr(arc, "_validate_pixels", fail)
    with pytest.raises(ValueError, match="synthetic validation failure"):
        arc.prepare("rfw", plan.root)
    assert not plan.destination.exists()
    pending = list(plan.destination.parent.glob("shared_v1_arc112.*.partial"))
    assert len(pending) == 1 and not (pending[0] / "COMPLETED").exists()
