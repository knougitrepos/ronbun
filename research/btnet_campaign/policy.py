"""Pinned lineage, Gate 0 academic-distribution basis receipt, and staged fail-closed authorization.

IMPORTANT: Never sets ``real_face_authority_confirmed=True`` when institutional IRB review
is unverified. Records the researcher's explicit academic-distribution-basis override
transparently with all unverified items preserved.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

WIN = sys.platform == "win32"

REPO_ROOT = Path("C:/ronbun" if WIN else "/mnt/c/ronbun")
FACEX_ROOT = Path("F:/FaceX-Zoo" if WIN else "/mnt/f/FaceX-Zoo")
CAMPAIGN_SUPPORT_DIR = REPO_ROOT / "publish/support/survface_btnet_campaign_20261225_v1"

G2_RUN_ID = "btnet_sf_shared_S_20261225T045329_a9e2543ece8c"
G2_RUN_DIR = Path("F:/ronbun_results/btnet_survface_v1" if WIN else "/mnt/f/ronbun_results/btnet_survface_v1") / G2_RUN_ID
G2_MANIFEST_SHA256 = "a43ade417540453b7e2c3526f17396f2f565b0f4c81dbbb4a73f409f4841014b"
G2_SMOKE_COMMITMENT = "c55162c5a791c28d53ac4933b8bc65189f7f7ae20f9e410b0add470352c32e35"

G2_STAGE2_FINAL_PATH = REPO_ROOT / "publish/support/survface_btnet_g2_transfer_20261225_v1/07_stage2_final.json"
G2_STAGE2_FINAL_SHA256 = "ebc912fdecc22a54d12e20015e0c78a80f4cd40425bb9ce0b1f689233ffb28ef"

G3_PREP_AUDIT_PATH = REPO_ROOT / "publish/support/survface_btnet_g3_prep_20261225_v1/03_g3_prep_audit.json"
G3_PREP_AUDIT_SHA256 = "bbe286f00a139e8a886747f8856367456572be3d19429e409ba62306b4e13254"

SURVFACE_ZIP_PATH = Path("F:/face_datasets/QMUL-SurvFace-v1.zip" if WIN else "/mnt/f/face_datasets/QMUL-SurvFace-v1.zip")
SURVFACE_ZIP_SHA256 = "2fbb0876bc4761217c6de5576905e2524b8ca50ad7905720a5b4b378a0ff8e13"
SURVFACE_DISK_DIR = Path("F:/face_datasets/QMUL-SurvFace" if WIN else "/mnt/f/face_datasets/QMUL-SurvFace")

LEGACY_FIQA_DIR = Path("F:/ronbun_results/facex_workflow/reproduction/survface_v1" if WIN else "/mnt/f/ronbun_results/facex_workflow/reproduction/survface_v1")
FIQA_QUALITY_SHA256 = "4222e03f578eb87d69517529d2103b27b29ef8553e2b734ec47bdcd552e2b1f6"
FIQA_CKPT_PATH = Path("F:/models/fiqa/CR-FIQA(L).pth" if WIN else "/mnt/f/models/fiqa/CR-FIQA(L).pth")
FIQA_CKPT_SHA256 = "5fca24736e4f8df5fbfc0f31ca533fbcca5eb119e2bad8fff751fe72c4c4d0fd"
FIQA_POP_SHA256 = "be171ed212db0c8115230a91d80df9db3a93cd5ea017218626cbc37dcd8dce4c"
FIQA_HASHES_SHA256 = "0c5025ee9aa1d0df61f09794376041729392c78a79c6678feabb5a92b33258c1"

G3_OUT_ROOT = Path("F:/ronbun_results/btnet_g3_v1" if WIN else "/mnt/f/ronbun_results/btnet_g3_v1")
G4_G7_OUT_ROOT = Path("F:/ronbun_results/btnet_pq_fbcc_v1" if WIN else "/mnt/f/ronbun_results/btnet_pq_fbcc_v1")

RONBUN_HEAD = "cedd4a6ceb3d108ce742688458ab5854d716064b"
FACEX_HEAD = "2011b9d2035196a116ec118c4a87b98bf19b2402"

GATE0_FILENAME = "00_gate0_authority_academic_basis.json"


def kst_now() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="milliseconds")


def sha_file(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_exclusive(path: Path, data: dict[str, Any]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    return sha_file(path)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _git_cmd(repo: Path, *args: str) -> list[str]:
    git_bin = "git" if WIN else "git.exe"
    repo_arg = str(repo)
    if not WIN and repo_arg.startswith("/mnt/"):
        parts = repo_arg.split("/", 3)
        repo_arg = f"{parts[2].upper()}:/{parts[3]}" if len(parts) == 4 else f"{parts[2].upper()}:/"
    return subprocess.check_output(
        [git_bin, "--no-optional-locks", "-C", repo_arg, *args],
        encoding="utf-8",
    ).splitlines()


def check_repo_immutability() -> dict[str, Any]:
    """Verify HEAD unchanged, zero tracked modifications in C:/ronbun and clean F:/FaceX-Zoo."""
    r_head = _git_cmd(REPO_ROOT, "rev-parse", "HEAD")
    r_tracked_diff = _git_cmd(REPO_ROOT, "diff", "--name-only")
    r_staged_diff = _git_cmd(REPO_ROOT, "diff", "--cached", "--name-only")
    f_head = _git_cmd(FACEX_ROOT, "rev-parse", "HEAD")
    f_status = _git_cmd(FACEX_ROOT, "status", "--short", "--branch")
    require(r_head == [RONBUN_HEAD], f"ronbun HEAD drift: {r_head}")
    require(not r_tracked_diff, f"ronbun tracked files modified: {r_tracked_diff}")
    require(not r_staged_diff, f"ronbun staged changes present: {r_staged_diff}")
    require(f_head == [FACEX_HEAD], f"facex HEAD drift: {f_head}")
    require(f_status == ["## full_change_v1"], f"facex not clean: {f_status}")
    return {
        "ronbun_head": RONBUN_HEAD,
        "ronbun_tracked_modifications": 0,
        "ronbun_staged_modifications": 0,
        "facex_head": FACEX_HEAD,
        "facex_clean": True,
        "ok": True,
    }


def write_gate0_academic_basis_receipt(support_dir: Path | None = None) -> tuple[Path, str]:
    """Create (or verify existing) Gate 0 academic-distribution-basis receipt.

    Does NOT fabricate institutional IRB approval: keeps ``real_face_authority_confirmed=False``
    and ``institutional_irb_determination="unverified_pending_before_submission"``.
    """
    base = CAMPAIGN_SUPPORT_DIR if support_dir is None else Path(support_dir)
    out = base / GATE0_FILENAME
    if out.exists():
        doc = read_json(out)
        require(doc.get("schema") == "btnet-campaign.gate0.academic-basis.v1", "Bad Gate 0 schema")
        require(doc.get("academic_distribution_basis_confirmed") is True, "Gate 0 basis not confirmed")
        require(doc.get("researcher_override_approved") is True, "Gate 0 override not approved")
        require(doc.get("real_face_authority_confirmed") is False, "Must not fabricate institutional approval")
        return out, sha_file(out)

    require(sha_file(G2_STAGE2_FINAL_PATH) == G2_STAGE2_FINAL_SHA256, "Stage-2 final SHA drift")
    require(sha_file(G3_PREP_AUDIT_PATH) == G3_PREP_AUDIT_SHA256, "G3 prep audit SHA drift")
    require(sha_file(G2_RUN_DIR / "run_manifest.json") == G2_MANIFEST_SHA256, "G2 manifest SHA drift")

    git_state = check_repo_immutability() if support_dir is None else {"skipped_for_test": True}
    doc = {
        "schema": "btnet-campaign.gate0.academic-basis.v1",
        "created_kst": kst_now(),
        "policy_mode": "academic_distribution_basis_researcher_override",
        "academic_distribution_basis_confirmed": True,
        "researcher_override_approved": True,
        "real_face_authority_confirmed": False,
        "institutional_irb_determination": "unverified_pending_before_submission",
        "duke_ms1m_lineage_unverified": True,
        "user_authorization_quote": (
            "2026-12-25T18:50:56+09:00 사용자 명시 지시: "
            "'학술 배포 근거 기준으로 Gate 0 조건 변경 후 즉시 진행' "
            "(QMUL 공식 홈페이지 학술 목적 허용, BTNet/InsightFace 비상업 연구 범위, "
            "로컬 전용 비공유·비재배포 조건; 기관 IRB 판단 및 투고처 계보 적합성은 미확인 상태로 기록)."
        ),
        "documented_academic_sources": {
            "QMUL-SurvFace": {
                "url": "https://qmul-survface.github.io/",
                "basis": "공식 홈페이지 학술·연구 목적 배포 허용 (원본 저작권은 원 권리자 귀속). 로컬 ZIP SHA-256 검증 완료.",
                "zip_sha256": SURVFACE_ZIP_SHA256,
            },
            "BTNet": {
                "url": "https://proceedings.bmvc2023.org/320/",
                "repo": "https://github.com/hehulingxiao/BTNet/tree/df06e02fa4cff2fafec52078ea6cf858f36d5f76",
                "basis": "BMVC 2023 공개 코드(MIT) 및 저자 배포 고정 가중치(Parent/FT). 로컬 8분기 SHA-256/격리 GPU 전달 PASS.",
            },
            "MS1MV3_lineage": {
                "url": "https://github.com/deepinsight/insightface#license",
                "basis": "InsightFace 비상업 연구 전용 안내. 원 MS1MV3 데이터 신규 다운로드·사용 없음.",
            },
            "CR-FIQA_L": {
                "url": "https://github.com/fdbtrs/CR-FIQA#license",
                "basis": "CC BY-NC 4.0 (Boutros et al., CVPRW 2023, Fraunhofer IGD, MS1MV2 계보). 출처·라이선스·변경 여부 명시 하에 G5~G7 사용.",
                "ckpt_sha256": FIQA_CKPT_SHA256,
                "quality_npy_sha256": FIQA_QUALITY_SHA256,
            },
        },
        "local_security_and_retention_scope": {
            "compute_environment": "Windows Local + WSL2 isolated sandbox (GTX 1080 Ti, host PyTorch checkpoint load forbidden)",
            "storage_roots": [str(G3_OUT_ROOT), str(G4_G7_OUT_ROOT)],
            "external_sharing_forbidden": True,
            "redistribution_forbidden": True,
            "git_commit_push_forbidden": True,
            "raw_faces_or_embeddings_in_chat_forbidden": True,
        },
        "unverified_items_retained": {
            "U1_institutional_irb": "unverified — 대학 IRB 심의/면제/비대상 확인 및 정보보안 공식 문서 미확보 (논문 투고 전 별도 확인 필요)",
            "U2_dukemtmc4reid_lineage": "unverified — SurvFace 내 DukeMTMC4ReID 파생 원천 개별 파일 매핑 미확정",
            "U3_msceleb_and_venue_policy": "unverified — MS-Celeb-1M 파생 고정 가중치 및 투고처 철회 데이터셋 정책 미확인",
            "U4_official_count_delta": "unverified_cause — 공식 총량 463,507장 대비 로컬 463,341장(-166장), 로컬 분모(G=60,294/K=60,423/U=121,736) 유지",
            "U6_ft_training_roster_and_external_digest": "unverified — FT 실제 학습 명단 및 외부 퍼블리셔 SHA-256 미공개 (fit/safety를 FR 미관측으로 주장하지 않음)",
        },
        "pinned_upstream": {
            "g2_manifest_sha256": G2_MANIFEST_SHA256,
            "g2_smoke_commitment": G2_SMOKE_COMMITMENT,
            "g2_stage2_final_sha256": G2_STAGE2_FINAL_SHA256,
            "g3_prep_audit_sha256": G3_PREP_AUDIT_SHA256,
        },
        "git_state": git_state,
    }
    digest = write_json_exclusive(out, doc)
    return out, digest


def write_stage_approval_receipt(
    filename: str,
    stage_name: str,
    token: str,
    prerequisite_receipts: dict[str, str],
    scope: dict[str, Any],
    *,
    support_dir: Path | None = None,
) -> tuple[Path, str]:
    base = CAMPAIGN_SUPPORT_DIR if support_dir is None else Path(support_dir)
    gate0_path = base / GATE0_FILENAME
    require(gate0_path.is_file(), f"Missing Gate 0 receipt: {gate0_path}")
    gate0_doc = read_json(gate0_path)
    require(
        gate0_doc.get("academic_distribution_basis_confirmed") is True
        and gate0_doc.get("researcher_override_approved") is True,
        "Gate 0 academic basis override not confirmed",
    )
    out = base / filename
    doc = {
        "schema": "btnet-campaign.stage-approval.v1",
        "created_kst": kst_now(),
        "stage": stage_name,
        "approved": True,
        "token": token,
        "policy_mode": "academic_distribution_basis_researcher_override",
        "real_face_authority_confirmed": False,
        "gate0_sha256": sha_file(gate0_path),
        "stage2_final_sha256": sha_file(G2_STAGE2_FINAL_PATH),
        "prerequisite_receipts": prerequisite_receipts,
        "scope": scope,
        "authorization_source": (
            "2026-12-25 조건부 일괄 승인 지시문(1~5단계) + "
            "2026-12-25T18:50:56+09:00 학술 배포 근거 기준 Gate 0 전환 명시 승인"
        ),
    }
    digest = write_json_exclusive(out, doc)
    return out, digest


def verify_stage_authorization(
    approval_path: Path,
    authority_path: Path,
    expected_stage: str,
    expected_token: str | None = None,
    *,
    required_prereqs: tuple[str, ...] = (),
) -> dict[str, Any]:
    approval_path = Path(approval_path)
    authority_path = Path(authority_path)
    require(sha_file(G2_STAGE2_FINAL_PATH) == G2_STAGE2_FINAL_SHA256, "Stage-2 final SHA mismatch")
    s2 = read_json(G2_STAGE2_FINAL_PATH)
    require(s2.get("status") == "PASS" and s2.get("g2_gpu_transfer_technical_ready") is True, "Stage-2 not PASS")

    require(authority_path.is_file(), f"Missing Gate 0 receipt: {authority_path}")
    auth = read_json(authority_path)
    require(auth.get("schema") == "btnet-campaign.gate0.academic-basis.v1", "Bad Gate 0 schema")
    require(
        auth.get("academic_distribution_basis_confirmed") is True
        and auth.get("researcher_override_approved") is True,
        "Gate 0 academic basis override not confirmed",
    )
    auth_sha = sha_file(authority_path)

    require(approval_path.is_file(), f"Missing approval receipt: {approval_path}")
    app = read_json(approval_path)
    require(app.get("approved") is True and app.get("stage") == expected_stage, "Stage approval mismatch")
    require(app.get("gate0_sha256") == auth_sha, "Approval gate0_sha256 mismatch")
    require(app.get("stage2_final_sha256") == G2_STAGE2_FINAL_SHA256, "Approval stage2_final_sha256 mismatch")
    token = app.get("token")
    require(isinstance(token, str) and len(token) >= 8, "Invalid approval token")
    if expected_token is not None:
        require(token == expected_token, "Approval token mismatch")
    prereqs = app.get("prerequisite_receipts", {})
    for key in required_prereqs:
        require(key in prereqs, f"Missing prerequisite binding: {key}")
    return {
        "authorized": True,
        "stage": expected_stage,
        "token": token,
        "policy_mode": auth["policy_mode"],
        "real_face_authority_confirmed": bool(auth.get("real_face_authority_confirmed", False)),
        "gate0_sha256": auth_sha,
        "approval_sha256": sha_file(approval_path),
    }


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "init-gate0":
        p, d = write_gate0_academic_basis_receipt()
        print(f"GATE0_OK path={p} sha256={d}", flush=True)
        return 0
    if cmd == "check-repos":
        print(json.dumps(check_repo_immutability(), ensure_ascii=False), flush=True)
        return 0
    raise SystemExit("usage: python -m research.btnet_campaign.policy <init-gate0|check-repos>")


if __name__ == "__main__":
    sys.exit(main())
