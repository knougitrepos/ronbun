"""Render the Korean report from the verified aggregate study tables."""

import argparse
import shutil
from pathlib import Path

import pandas as pd

from research.experiments.facex_direction_publish import GROUPS, verify_completed
from research.experiments.facex_direction_study import DESTINATION, HEADS, read_json
from research.runtime.hashing import sha256_file


REPORT = Path("publish/SurvFace_공통방향제거_압축FBCC_및_초기Epoch진단_20261211_v1.md")
HEAD_LABELS = {"adaface": "AdaFace", "arcface": "ArcFace", "cosface": "CosFace", "magface": "MagFace"}


def markdown_table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| --- |" + " ---: |"*(len(headers)-1)]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def percent(rate):
    return f"{100*rate:.2f}"


def cell(row):
    return f"{percent(row.tp_rate)} / {percent(row.fp_rate)}"


def render(bundle):
    manifest = read_json(bundle / "manifest.json")
    if (manifest["status"] != "completed" or manifest["run_uid"] != bundle.name or
            (bundle / "COMPLETED").read_text().strip() != sha256_file(bundle / "manifest.json")):
        raise ValueError("Invalid completed bundle")

    def table(name):
        if sha256_file(bundle / name) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Changed bundle table: {name}")
        return pd.read_csv(bundle / name, float_precision="round_trip")

    surv = table("partA_survface_summary.csv")
    gate = table("partA_direction.csv")
    epoch = table("partB_epoch_trajectory.csv")
    paired = table("partB_selected_epoch.csv")
    sensitivity = table("partA_duplicate_sensitivity.csv")
    iso = table("partA_iso_fp.csv")
    quality = table("partA_fiqa_resources.csv").iloc[0]

    origin = surv.query("profile == 'origin_1024' and stage == 'global_safe' and target == .1")
    index = origin.set_index(["head","arm"])
    origin_table = markdown_table(["모델", "원본 744", "원본 372", "방향 제거 372", "자동 게이트 372"], [
        (HEAD_LABELS[h], *[cell(index.loc[h,a]) for a in ("raw_full744","raw_split372","top10_split372","auto_gate_split372")])
        for h in HEADS
    ])
    mag = index.loc["magface", "top10_split372"]
    mag_raw = index.loc["magface", "raw_split372"]
    mag_fbcc = surv.query("head == 'magface' and arm == 'top10_split372' and profile == 'origin_1024' and stage == 'continuous_fiqa' and target == .1").iloc[0]
    gate_table = markdown_table(["모델", "전체 평균 길이", "상위 10% 평균 길이", "상위 질의 수", "변환"], [
        (HEAD_LABELS[r.head], f"{r.fit_all_length:.3f}", f"{r.fit_top_length:.3f}", r.top10_count,
         "적용" if r.gate_applies else "원본 유지") for r in gate.itertuples()
    ])
    overt = sensitivity.query("target == .1 and policy == 'global_safe' and arm == 'top10_split372'")
    dup_table = markdown_table(["모델", "방향 cosine", "전체 갤러리 TPIR / FPIR", "44장 제외 TPIR / FPIR"], [
        (HEAD_LABELS[h], f"{b.direction_cosine:.8f}", f"{percent(a.tpir)} / {percent(a.realized_fpir)}",
         f"{percent(b.tpir)} / {percent(b.realized_fpir)}")
        for h, pair in overt.groupby("head", sort=False)
        for a,b in [tuple(pair.sort_values("excluded_gallery_images").itertuples())]
    ])
    folds = pd.concat([table(f"partA_transfer_rollup_{dataset}_{group}.csv")
                       for dataset, groups in GROUPS.items() for group in groups], ignore_index=True)
    selected_pairs = folds.query("target == .1 and stage == 'continuous_fiqa' and profile == 'origin_1024'")
    transfer = []
    for (dataset, group), subset in selected_pairs.groupby(["dataset","group"], sort=False):
        for arm in ["raw_split372","top10_split372","auto_gate_split372"]:
            part = subset[subset.arm.eq(arm)]
            transfer.append((dataset.upper()+" "+group, arm,
                             f"{percent(part.tp_rate.min())}–{percent(part.tp_rate.max())}",
                             f"{percent(part.fp_rate.min())}–{percent(part.fp_rate.max())}",
                             f"{int(part.exceeded_folds.min())}–{int(part.exceeded_folds.max())}",
                             percent(part.max_fold_fmr.max())))
    transfer_table = markdown_table(["평가 그룹","팔","TAR 범위 (%)","FMR 범위 (%)","초과 fold 범위","최대 fold FMR (%)"], transfer)

    comparison = paired.query("policy == 'global_safe' and target == .1")
    ep_table = markdown_table(["모델", "선택 Epoch", "Epoch 40 TPIR / FPIR", "선택 TPIR / FPIR", "차이 %p [95% 구간]"], [
        (HEAD_LABELS[r.head], r.selected_early_epoch,
         f"{percent(r.reference_tp/r.registered)} / {percent(r.reference_fp/r.non_mated)}",
         f"{percent(r.candidate_tp/r.registered)} / {percent(r.candidate_fp/r.non_mated)}",
         f"{r.delta_tpir_pp:+.2f} [{r.paired_ci_pp_low:+.2f}, {r.paired_ci_pp_high:+.2f}]")
        for r in comparison.itertuples() if r.comparison == "selected_minus_40"
    ])
    combined = markdown_table(["모델", "선택 Epoch", "원본 TP / FP", "변환 후 TP / FP", "TPIR 차이 %p [95% 구간]"], [
        (HEAD_LABELS[r.head], r.selected_early_epoch, f"{r.reference_tp:,} / {r.reference_fp:,}",
         f"{r.candidate_tp:,} / {r.candidate_fp:,}",
         f"{r.delta_tpir_pp:+.2f} [{r.paired_ci_pp_low:+.2f}, {r.paired_ci_pp_high:+.2f}]")
        for r in comparison.itertuples() if r.comparison == "projected_minus_selected"
    ])
    recal = surv.query("applicable and stage == 'continuous_fiqa' and target == .1")
    profile_table = markdown_table(["표현", "원본 372 목표 충족", "방향 제거 목표 충족", "자동 게이트 목표 충족"], [
        (profile, *[str(int(rows.loc[rows.arm.eq(arm),"target_met"].sum()))+"/4"
                 for arm in ("raw_split372","top10_split372","auto_gate_split372")])
        for profile, rows in recal.groupby("profile", sort=False)
    ])
    iso_pivot = iso[iso.stage.isin(["continuous_const","continuous_fiqa"])].pivot(
        index=["head","arm","profile","target","matched_fp"], columns="stage", values="tp")
    iso_pivot["fiqa_wins"] = iso_pivot.continuous_fiqa > iso_pivot.continuous_const
    iso_counts = iso_pivot.reset_index().groupby(["target","arm"]).fiqa_wins.sum()
    iso_table = markdown_table(["목표 FPIR","원본 744","원본 372","방향 제거","자동 게이트"], [
        (f"{t:.0%}", *[str(int(iso_counts[t,arm]))+"/20" for arm in
                       ("raw_full744","raw_split372","top10_split372","auto_gate_split372")])
        for t in (.01,.05,.10,.20)
    ])
    cost = table("partA_resources.csv")
    p = cost[cost.transformed & cost.profile.eq("pca_256")].iloc[0]
    q = cost[cost.transformed & cost.profile.eq("pq_1024_m32_b8")].iloc[0]
    c = manifest["counts"]
    body = f"""# SurvFace 공통 방향 제거, 압축·FBCC 및 초기 Epoch 진단

2026-12-11 KST · `{bundle.name}` · 기준 보고서 `facex-ee4ea2091ff94d40dedafd71`

[결과 해석 안내]({(bundle/'HOW_TO_READ.md').as_posix()}) · [집계 및 파일 출처]({(bundle/'manifest.json').as_posix()})

## SurvFace에서 방향 추정과 임계값 적합의 분리

기존 미등록 fit 744명을 seed 8972의 인물 해시로 372명씩 나눴다. safety 320명은 별도 유지했다. Origin에서 목표 FPIR 10%의 Global-safe 결과를 아래에 제시한다. 각 칸은 TPIR@20과 실제 FPIR이며 단위는 %다. 등록 질의 60,423장, 미등록 질의 121,736장이다.

{origin_table}

MagFace는 같은 372명 보정 조건에서 정답 {int(mag_raw.tp):,}→{int(mag.tp):,}건, 오탐 {int(mag_raw.fp):,}→{int(mag.fp):,}건이었다. 분할 후 Global-safe의 목표 충족 여부는 `{bool(mag.target_met)}`다. 방향 제거를 적용한 MagFace에서 FBCC의 TPIR@20은 {percent(mag_fbcc.tp_rate)}%, 실제 FPIR은 {percent(mag_fbcc.fp_rate)}%였고 목표 충족 여부는 `{bool(mag_fbcc.target_met)}`다. 이 대조는 방향 추정과 임계값 적합의 표본이 겹치지 않은 상태에서 효과를 측정한다. 표본 겹침이 이전 오탐 초과의 유일한 원인인지까지 분리하려면 여러 고정 인물 분할의 반복이나 교차 적합이 필요하다.

### 자동 게이트와 동일 바이트 민감도

아래 게이트는 전체 방향 길이 0.50 미만이고 상위 10% 방향 길이 0.90 이상일 때 작동한다. 시험 자료는 이 결정에 사용하지 않았다.

{gate_table}

아래 표는 변환 팔에서 보정 갤러리 44장을 제외하고 방향과 임계값을 재적합한 Origin 대조다. 시험 집단은 고정했다. 등록 보정 인물은 FR 학습에 포함됐으며, 같은 파일의 바이트 중복만 조사했다.

{dup_table}

## 압축·FBCC 운영점 및 같은 오탐 비교

변환 공간의 SurvFace 개발 벡터에서 PCA 256차원 및 PQ 128·64·32바이트를 적합했다. 0-A는 팔 내 Origin fit 경계를 유지하며 PQ에는 적용하지 않는다. 0-B, Global-safe, const, FBCC는 각 점수 공간에 맞춘다. 아래는 FBCC의 목표 FPIR 10% 충족 헤드 수다.

{profile_table}

같은 오탐 건수에서 FBCC의 TPIR이 const보다 높은 조건 수다. 팔마다 4개 헤드와 5개 표현을 비교했다. 같은 코호트를 공유하며, 사후 잔차 경계로 오탐을 맞춘 결과다.

{iso_table}

## 정렬 LFW·RFW 전이

Origin FBCC, 목표 FMR 10%에서 네 헤드의 범위를 표시한다. 각 그룹은 공식 10 fold다. 같은 행의 범위 양끝은 서로 다른 헤드에서 나올 수 있다. 다섯 표현의 그룹·fold별 수치는 번들에 있다. 시험 쌍에 화질을 재적합하지 않았다.

{transfer_table}

## 저장된 Epoch와 조기 종료

Epoch 1·3·4·5·10·20·40을 FP32 CUDA 평가 모드로 추론했다. 선택은 보정 분할 기준 FPIR 10%의 TPIR@20으로 고정했다. 보정 미등록 fit과 safety는 FR 학습에 미노출이지만 등록 보정 인물은 FR 학습에 참여했다. 아래는 Global-safe에서 같은 공식 시험 질의를 비교한 결과다.

{ep_table}

같은 선택 Epoch에서 원본과 투영을 모두 372명 threshold fit 및 320명 safety로 맞춘 추가 효과다. 정답과 오탐은 각각 60,423장과 121,736장 기준이다. 구간은 고정 모델·갤러리·경계에서의 등록 신원별 paired bootstrap이다.

{combined}

## 저장 및 계산 비용

- 방향 1개는 float32 1,024개로 4,096바이트다. 투영은 각 임베딩에서 길이 1,024의 내적, 방향 성분 차감 및 L2 정규화가 필요하다. 1,024차원 Origin 저장 크기는 그대로다.
- PCA 256의 벡터는 1,024바이트이고 평균·성분 행렬은 {int(p.codec_parameter_bytes):,}바이트다. PQ 8비트의 코드북은 프로파일별 {int(q.codec_parameter_bytes):,}바이트로, 코드는 벡터당 128·64·32바이트다. 수치는 코드북 및 벡터 payload 기준이며 DB 페이지·인덱스·신원 메타데이터 비용은 별도로 측정해야 한다.
- CR-FIQA-{quality.model_variant} 체크포인트는 {int(quality.checkpoint_bytes):,}바이트다. 기존 화질 캐시를 사용했고 점수는 이미지당 float32 4바이트다. 별도 GPU 표본 {int(quality.sample_images)}장, 배치 {int(quality.batch_size)}의 전처리·전송 포함 측정 중앙값은 {quality.median_ms_per_image:.2f}ms/장이다. 디스크 읽기와 얼굴 정렬은 측정 범위 밖이다.

## 해석과 clean_v3 다음 단계

개입 시점과 방향 제거 전후는 서로 다른 연구 질문이다. 조기 Epoch의 개선과 동일 Epoch 후처리의 개선을 각각 기록했다. 어떤 모델만 시험 결과를 보고 후처리하는 정책의 성능은 추정하지 않았다. 새 clean_v3 대조 실험에서는 독립 개발 신원을 미리 떼고, 같은 Parent에서 미세조정 길이만 바꿔 등록자 순위 실패와 점수 실패를 분리하는 편이 적절하다. 이번 결과는 이미 관찰된 시험 코호트를 사용한 탐색이며 두 개입의 일반화를 보장하지 않는다.

학습된 지도 임베딩에서 서로 다른 식별 곤란 얼굴이 모일 수 있다는 관측은 [Deng 등, WACV 2023](https://openaccess.thecvf.com/content/WACV2023/papers/Deng_Harnessing_Unrecognizable_Faces_for_Improving_Face_Recognition_WACV_2023_paper.pdf)와 일치한다. [Chai 등, CVPR 2023](https://doi.org/10.1109/CVPR52729.2023.00960)은 해당 군집을 고려한 표현 학습을 다룬다. [Ahn 등, IEEE TIFS 2024](https://doi.org/10.1109/TIFS.2024.3426973)의 Table I은 별도의 공식 비교 수치다. 이번 집계에서 보이는 차이를 원 논문 전체 재현 격차의 원인으로 환산하지 않았다.

## 검증

SurvFace 단계 {c['survface']:,}행, 전이 fold 단계 {c['pair_folds']:,}행, Iso-FP {c['iso_fp']:,}행, Epoch {c['epoch']:,}행을 검산했다. 기존 보고서에 대응하는 기준선 {c['baseline_replayed']:,}개를 대조했고, 정답 또는 오탐 건수가 다른 조건은 {c['baseline_count_differences']:,}개였다. 차이가 있는 조건은 [검산 CSV]({(bundle/'partA_baseline_differences.csv').as_posix()})에서 확인할 수 있다. 소스·체크포인트·캐시·파일별 해시, 보존 설정과 업로드 순서는 [manifest]({(bundle/'manifest.json').as_posix()})에 있다. 기존 129개 입력 소스 지문을 대조했다.
"""
    if set(epoch.epoch) != {1,3,4,5,10,20,40}:
        raise ValueError("Report requires the full epoch grid")
    return body


def clean_owned_scratch(bundle):
    manifest = verify_completed(bundle)
    execution = manifest["sources"]["execution"]
    requested = execution.get("clean_run_scratch")
    if manifest["keep_raw_results"] or not requested:
        return
    scratch = Path(requested)
    if not scratch.exists():
        return
    scratch = scratch.resolve(strict=True)
    if (scratch.parent != DESTINATION.resolve(strict=True)
            or bundle.resolve(strict=True).parent != scratch.parent
            or not scratch.name.startswith(".stage1-") or not scratch.name.endswith(".partial")
            or read_json(scratch/"phase_execution.json") != execution
            or not all((scratch/name).is_file() for name in ("partA_iso.csv","partB_epoch_trajectory.csv"))
            or any((scratch/f"{phase}.lock").exists() for phase in ("calibration","epochs"))):
        raise ValueError("Scratch ownership or completion could not be established")
    shutil.rmtree(scratch)
    print(f"Removed the completed run's verified scratch: {scratch}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    content = render(args.bundle)
    with args.report.open("x", encoding="utf-8") as stream:
        stream.write(content)
    clean_owned_scratch(args.bundle)


if __name__ == "__main__":
    main()
