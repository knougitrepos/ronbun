"""Empty, malformed and tampered fixture tests. No mounted dataset is needed."""

import ast
import io
import json
import sys
from zipfile import ZipFile

import pytest
from PIL import Image

from research.btnet_survface import job
from research.btnet_survface.common import (
    CONFIG_SHA,
    ROOT,
    ContractError,
    branch,
    config,
    contained,
    dump_json,
    fingerprint,
    hex_hash,
)
from research.btnet_survface.files import ALLOWED, development_manifest, location, smoke_plan
from research.btnet_survface.inventory import _archive, _disk_file, image_header, jpeg_dimensions
from research.btnet_survface.ledger import ImageRef, check_key, class_index
from research.btnet_survface.partition import (
    Split,
    collisions,
    derive,
    pairwise,
    prior_groups,
    repeated,
    replacement,
)
from research.btnet_survface.replay import expected_roles


def fake(role, sid, i, digest=None):
    prefix = {
        "G": "Face_Identification_Test_Set/gallery",
        "K": "Face_Identification_Test_Set/mated_probe",
        "U": "Face_Identification_Test_Set/unmated_probe",
    }.get(role, "training_set/" + sid)
    uid = f"id_{role}_{sid}_{i}"
    return ImageRef(
        f"{prefix}/{sid}_cam1_{i}.jpg",
        uid,
        sid,
        role,
        digest or hex_hash(uid.encode()),
        i,
        width=14,
        height=15,
    )


def test_class_mapping_is_first_appearance_and_must_be_contiguous():
    assert class_index([4, 4, 8, 10, 10, 2]) == {4: 0, 8: 1, 10: 2, 2: 3}
    for bad in ([1, 2, 1], [1, -2], [1, 0, 2], [1, 2.0], [1, True]):
        with pytest.raises(ContractError):
            class_index(bad)


def test_source_ids_not_namespaced_and_anonymous_u_not_a_person():
    check_key("Face_Identification_Test_Set/unmated_probe/distractors_48.jpg", "", "U")
    check_key("training_set/20/20_7.jpg", "20", "fit")
    check_key("training_set/1/1_cam30_10.jpg", "1", "P")
    for key, sid, role in [
        ("training_set/12/13_cam2_3.jpg", "12", "fit"),
        ("training_set/01/01_cam2_3.jpg", "01", "P"),
        ("training_set/1/../12_cam2_3.jpg", "12", "safety"),
        ("Face_Identification_Test_Set/gallery/distractors_1.jpg", "", "G"),
        ("Face_Identification_Test_Set/mated_probe/2_1.jpg", "2", "Kd"),
        ("Face_Identification_Test_Set/unmated_probe/distractors_1.jpg", "7", "U"),
    ]:
        with pytest.raises(ContractError):
            check_key(key, sid, role)


def test_directory_escape_and_payload_pins(tmp_path):
    for bad in ("../model", "a/../file", "/x", "C:/x", "x\\y", "x//y", "a:secret", "bad."):
        with pytest.raises(ContractError):
            contained(tmp_path, bad)
    for intent, role in ALLOWED.items():
        f = tmp_path / location(role)
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(b"fake ledger")
        receipt = {location(role): fingerprint(f)}
        assert development_manifest(tmp_path, intent, receipt) == f
        f.write_bytes(b"alteration")
        with pytest.raises(ContractError):
            development_manifest(tmp_path, intent, receipt)
    for intent in ("test", "K", "U", "G", "quarantine", "Gd", "../official/K.csv"):
        with pytest.raises(ContractError):
            development_manifest(tmp_path, intent, {})


def test_jpeg_metadata_without_decode_and_byte_drift(tmp_path):
    stream = io.BytesIO()
    Image.new("RGB", (29, 18), (10, 40, 99)).save(stream, format="JPEG")
    raw = stream.getvalue()
    assert jpeg_dimensions(raw) == (29, 18)
    row = fake("P", "4", 1, hex_hash(raw))
    source = tmp_path / row.path
    source.parent.mkdir(parents=True)
    source.write_bytes(raw)
    assert _disk_file(str(tmp_path), row) == (row.digest, len(raw), 29, 18, "JPEG")
    source.write_bytes(raw + b"changed")
    with pytest.raises(ContractError):
        _disk_file(str(tmp_path), row)
    mono = io.BytesIO()
    Image.new("L", (5, 7)).save(mono, format="JPEG")
    for invalid in [b"", b"\xff\xd8\xff\xda\x00\x02", b"\xff\xd8\xff\xc0", raw[:40], mono.getvalue()]:
        with pytest.raises(ValueError):
            jpeg_dimensions(invalid)


def test_truecolor_png_in_a_jpg_path_and_header_integrity(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (14, 28), (3, 45, 150)).save(buf, format="PNG")
    raw = buf.getvalue()
    assert image_header(raw) == (14, 28, "PNG")
    row = fake("P", "4", 1, hex_hash(raw))
    source = tmp_path / row.path
    source.parent.mkdir(parents=True)
    source.write_bytes(raw)
    assert _disk_file(str(tmp_path), row) == (row.digest, len(raw), 14, 28, "PNG")
    bad = bytearray(raw)
    bad[30] ^= 1
    rgba = io.BytesIO()
    Image.new("RGBA", (3, 4)).save(rgba, format="PNG")
    for broken in (bytes(bad), raw[:24], rgba.getvalue(), b"bad"):
        with pytest.raises(ContractError):
            image_header(broken)


def test_unexpected_zip_image_stops_without_extraction(tmp_path):
    path = tmp_path / "fixture.zip"
    with ZipFile(path, "w") as z:
        z.writestr("base/training_set/1/1_cam1_1.jpg", b"not permitted")
    with pytest.raises(ContractError):
        _archive(tmp_path / "base", path, {}, {})
    assert not (tmp_path / "base").exists()


def _toy():
    items = []

    def add(role, sid, n):
        items.extend(fake(role, sid, i) for i in range(n))

    # Four affected IDs reproduce all seven classes of collision plus within-P.
    add("Gd", "1", 109)
    add("Kd", "1", 109)
    add("Gd", "2", 91)
    add("Kd", "2", 91)
    add("P", "3", 204)
    add("P", "4", 3)
    add("P", "5", 216)
    add("P", "6", 184)
    add("P", "7", 184)
    add("fit", "8", 2)
    add("safety", "9", 2)
    add("U", "10", 87)
    d = {r.uid: r for r in items}
    for i in range(87):
        d[f"id_U_10_{i}"].digest = d[f"id_{'Gd' if i < 44 else 'Kd'}_1_{i}"].digest
    for i in range(132):
        d[f"id_P_3_{i}"].digest = d[f"id_{'Gd' if i < 66 else 'Kd'}_2_{i % 66}"].digest
    d["id_P_4_0"].digest = d["id_P_4_1"].digest
    return {r.path + ":" + r.origin: r for r in items}


def test_complete_train_id_quarantine_promotion_and_no_score_inputs():
    rows = _toy()
    # Give the toy Gd and Kd distinct filenames, as in the genuine layout.
    for ref in rows.values():
        if ref.origin == "Kd":
            ref.path = ref.path.replace("cam1", "cam2")
    rows = {r.path: r for r in rows.values()}
    policy = config()["S"]
    for label in ("K", "U", "K+U"):
        policy["expected_duplicate_groups"].pop(label)
    chosen = derive(rows, policy)
    again = derive(dict(reversed(list(rows.items()))), policy)
    independent, _ = expected_roles(rows)
    assert set(chosen.quarantined) == {"1", "2", "3", "4"}
    assert len(chosen.buckets["quarantine"]) == 607
    assert len(chosen.buckets["Gd"]) == len(chosen.buckets["Kd"]) == 200
    assert len(chosen.buckets["P"]) == 184 and len(chosen.buckets["U"]) == 87
    for role, members in chosen.buckets.items():
        assert {r.path for r in members} == {r.path for r in again.buckets[role]}
        assert all(independent[r.path] == role for r in members)
    assert not repeated(r for x in ("P", "Gd", "Kd", "fit", "safety", "U") for r in chosen.buckets[x])
    for name in ("fit", "safety", "U"):
        assert chosen.buckets[name] == prior_groups(rows.values())[name]


def test_fail_on_fit_conflict_unexpected_count_and_ambiguity():
    bad = [fake("fit", "11", 0, "ab"), fake("U", "30", 1, "ab")]
    with pytest.raises(ContractError):
        collisions(bad, {"expected_duplicate_groups": {"U+fit": 1}})
    with pytest.raises(ContractError):
        collisions(_toy().values(), config()["S"])
    with pytest.raises(ContractError):
        replacement([fake("P", "1", 0)], [[184, 2, 92]])
    with pytest.raises(ContractError):
        replacement(bad, [[2, 1, 1]])


def test_named_id_and_byte_intersections_independently_rejected():
    policy = {
        "counts_ids_images": {"fit": [1, 1], "safety": [1, 1], "U": [1, 1]},
        "permitted_identity_intersections": [],
        "U_anonymous_images": 0,
    }
    for sid, digest in (("2", "yy"), ("3", "xx")):
        small = {
            "fit": [fake("fit", "2", 1, "xx")],
            "safety": [fake("safety", sid, 1, digest)],
            "U": [fake("U", "8", 0, "uu")],
        }
        with pytest.raises(ContractError, match="Role intersection|Active split"):
            pairwise(small, original=False, policy=policy)


def test_smoke_never_opens_a_file_or_uses_a_test_key():
    rows = [fake("P", str(i), i) for i in range(12)]
    for i, r in enumerate(rows):
        r.width = r.height = (7, 14, 28, 29)[i % 4]
    split = Split({"P": rows}, {}, {}, [])
    plan = smoke_plan(split, config())
    assert plan["state"] == "HOLD" and plan["enough_for_prespecified_plan"]
    assert sum(map(len, plan["sample_keys"].values())) == 8
    assert plan["images_inferred"] == plan["images_decoded"] == plan["checkpoint_loads"] == 0
    assert [branch(x.width, x.height) for x in rows][:4] == [7, 14, 28, 112]
    split.buckets["P"].append(fake("K", "100", 109))
    with pytest.raises(ContractError):
        smoke_plan(split, config())


def test_no_stage_authorizes_execution_by_import_or_default(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    job.main([])
    result = json.loads(capsys.readouterr().out)
    assert result["operation"] == "plan_only" and not result["G3_authorized"]
    assert result["smoke"] == "HOLD" and not list(tmp_path.iterdir())
    with pytest.raises(ContractError):
        job.main(["--build-metadata"])
    with pytest.raises(ContractError):
        job.main(["--build-metadata", "--run-id", "x", "--approve-config-sha256", CONFIG_SHA])
    assert not list(tmp_path.iterdir())


def test_create_new_failure_and_missing_completion_rejected(tmp_path):
    root = tmp_path / ("btnet_sf_shared_S_20261225T000000_" + CONFIG_SHA[:12])
    with pytest.raises(RuntimeError):
        with job.new_run(root):
            dump_json(root / "receipt.json", {"preserve": True})
            raise RuntimeError("synthetic-failure")
    assert (root / "FAILED.json").is_file() and not (root / "COMPLETED").exists()
    with pytest.raises(FileExistsError):
        with job.new_run(root):
            pytest.fail("Reopened historical output")
    with pytest.raises(FileExistsError):
        dump_json(root / "receipt.json", {})
    with pytest.raises(ContractError):
        job.verify(root, "00" * 32)
    assert json.loads((root / "receipt.json").read_text())["preserve"]


def test_source_code_has_no_forbidden_load_fit_or_startup_calls():
    for file in (ROOT / "research/btnet_survface").glob("*.py"):
        parsed = ast.parse(file.read_text(encoding="utf-8"))
        for node in ast.walk(parsed):
            if isinstance(node, ast.Call):
                assert ast.unparse(node.func) not in {
                    "eval",
                    "exec",
                    "torch.load",
                    "torch.jit.load",
                    "pickle.load",
                    "np.load",
                    "Image.open",
                    "torch.cuda.init",
                    "torch.cuda.is_available",
                    "os.system",
                    "train",
                    "fit_codecs",
                    "fit_continuous_threshold",
                    "subprocess.Popen",
                }
                assert getattr(node.func, "attr", "") not in {
                    "extractall",
                    "extract",
                    "fit",
                    "train",
                    "cuda",
                }
    assert sys.version_info[:2] >= (3, 11)
