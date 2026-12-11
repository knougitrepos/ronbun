"""Validate and publish the standalone direction and epoch study."""

import argparse
import json
import math
import os
import runpy
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from research.experiments.facex_direction_calibration import ARMS, ORIGIN, STAGES, pair_rollup
from research.experiments.facex_direction_study import (
    DESTINATION, EPOCHS, FACEX, HEADS, KEEP_RAW_RESULTS, ROOT, SEED, SOURCE, TARGETS,
    GATE_ALL_MAX, GATE_TOP_MIN, read_json, pinned_report, select_early_epoch,
)
from research.experiments.facex_inputs import write_json
from research.runtime.hashing import canonical_sha256, sha256_file
from research.runtime.storage import artifact_lock


PROFILES = {ORIGIN, "pca_256", "pq_1024_m128_b8", "pq_1024_m64_b8", "pq_1024_m32_b8"}
GROUPS = {"lfw": ["all"], "rfw": ["African", "Asian", "Caucasian", "Indian"]}
GUIDE = """# SurvFace 공통 방향 제거와 초기 체크포인트 진단

## 결과를 읽는 순서

1. `partA_direction.csv`에서 보정 자료만으로 결정한 모델별 자동 게이트를 확인한다.
2. `partA_survface_summary.csv`에서 각 헤드·팔·압축 프로파일·목표에 대해 실제 FPIR과 TPIR@20을 함께 확인한다.
3. `partA_lfw_rfw_transfer.csv`는 Origin 전이 개요다. `partA_transfer_<dataset>_<group>_<head>_<profile>.csv`에 네 팔·열 fold의 모든 단계가 있다. `partA_transfer_rollup_<dataset>_<group>.csv`는 합산 TAR/FMR, 목표 초과 fold 수와 최대 fold FMR이다.
4. `partA_iso_fp.csv`는 SurvFace의 동등 오탐 진단이다. `partA_isofp_<dataset>_<group>_<head>_<profile>.csv`는 fold별 사후 진단이다. 필요한 데이터셋·그룹·헤드·압축 조건의 파일만 추가한다.
5. `partB_epoch_trajectory.csv`는 전체 Epoch 결과다. `partB_selected_epoch.csv`는 선택·Epoch 40의 같은 시험 질의에서의 건수 차이를 담는다.
6. `partA_duplicate_sensitivity.csv`에서 보정 갤러리 44장 제외 유무의 Origin ROC·Global-safe와 방향 벡터 유사도를 비교한다. `partA_resources.csv` 및 `partA_timing.csv`에 검색 표현의 비용이 있다.

## 실험 조건

- 점수·화질 입력은 고정 FaceX 완료 보고서에 연결된 캐시다. 얼굴인식의 가중치와 기존 캐시는 보존했다. Part A의 SurvFace 등록 질의는 60,423장, 미등록은 121,736장이다. LFW는 6,000쌍, RFW는 네 그룹에서 24,000쌍을 평가한다. 양성·음성 분모는 각 행에 있다.
- `raw_full744`는 기존 크기의 fit, `raw_split372`는 작은 fit과 원본 표현이다. `top10_split372`는 보정용 미등록 direction 부분에서 상위 최고 코사인의 평균 방향을 구해 제거한다. `auto_gate_split372`는 전체 방향 길이 0.50 미만 및 상위 방향 길이 0.90 이상일 때만 변환한다. 해시 문자열은 `8972:identity_id`이고 서명 정렬의 첫 372명이 direction 쪽이다. safety 320명은 최종 안전 보정에 사용한다.
- LFW·RFW는 타깃 데이터의 기존 그룹·fold별 fit/safety를 사용한다. SurvFace 방향 및 개발 코드북은 그대로 공유한다. 같은 표현을 쓰는 두 팔의 전이 결과는 동일하며 독립 반복으로 계산할 수 없다.
- `0-A`는 같은 팔의 Origin fit 임계값을 동결한다. PQ ADC에서는 적용 불가다. `0-B`는 프로파일별 fit 경계, Global-safe는 safety를 반영한 경계, const는 화질을 상수로 둔 보정, FBCC는 CR-FIQA를 입력으로 둔 보정이다. 실제 FPIR이나 FMR이 목표를 넘으면 목표 미충족이며 반올림 전 값으로 판정한다.
- `tp_rate`는 SurvFace의 TPIR@20, LFW·RFW의 TAR다. 비율 0.1은 10%를 뜻한다. `rank_fail`은 정답이 상위 20개 밖인 건수, `threshold_fail`은 순위 통과 후 정답 점수 미달 건수다. 1:1에서는 순위 조건이 없다. `tp_ci_low/high` 및 const 대비 구간은 등록 신원(쌍은 왼쪽 genuine 신원)을 단위로 한 조건부 95% bootstrap이며 방향·보정 집합과 seed 변동을 반영하지 않는다. FMR 최대값과 초과 fold 수는 fold 단위의 변동을 나타낸다.
- Iso-FP는 점수에서 각 시험 행에 적용한 임계값을 뺀 뒤, 동점을 보존하며 목표 이내에서 모두 성립하는 오탐 수를 찾는다. 이 재조정은 시험 자료를 쓰며 사후 진단이다. SurvFace의 genuine 잔차는 정답 점수에서 계산한다. 각 고정 목표별 비교이며 여러 목표를 하나의 정책으로 취급하지 않는다.
- Part B는 가중치를 추론 전용으로 불러온다. 보정 분할 FPIR 10%의 TPIR로 Epoch 1·3·4·5·10·20 중 하나를 고른다. 동점은 이른 Epoch로 한다. 미등록 fit/safety는 FR 학습에서 제외됐다. 보정 갤러리·등록 보정 질의 인물은 기존 프로토콜에서 FR 학습에 포함됐다. 공식 시험 ROC는 사후 진단이며 선택에 사용하지 않았다. `unknown_top10_length`는 평가 미등록 최고점 상위 10%의 단위 평균 벡터 길이이고 방향 추정에는 사용하지 않는다.
- 시험 점수로 학습하거나 배포 성능을 보장하지 않는다. 과거 동일 시험 자료에서 관찰한 가설을 검토했으므로 일반화 확인에는 별도 확인 코호트가 필요하다.

## 보존 및 완료

`manifest.json`의 `keep_raw_results`가 실제 정책이다. 기본 False에서는 상세 점수와 개별 임베딩을 게시하지 않는다. 원본 캐시와 체크포인트를 재사용해 다시 계산할 수 있다. True에서는 이번 실행의 상세 결과 폴더도 보존한다. 두 모드에서 사진과 가중치는 원래 경로에 남는다. 완료 조건은 상태 completed, manifest SHA-256을 담은 `COMPLETED` 및 모든 열거 파일의 해시 일치다. 파일별 예상 토큰 수는 UTF-8 바이트를 3으로 나눈 추정치이며 모델에 따라 달라진다.

## 재현 명령

저장소 루트에서 아래 두 계산을 같은 새 작업 경로에 실행한다. 첫 명령은 CPU 압축·검색, 둘째는 GTX 1080 Ti에서 FP32 체크포인트 추론을 사용한다. 작업 디렉터리는 최종 run의 경로와 구분한다. 중단 시 같은 작업 디렉터리에서 완료된 헤드 집계를 읽는다.

```powershell
py -3.11 -B -u -m research.experiments.facex_direction_study calibration --cpu-threads 4 --scratch <외부_작업_경로>
py -3.11 -B -u -m research.experiments.facex_direction_study epochs --batch-size 128 --scratch <외부_작업_경로>
py -3.11 -B -m research.experiments.facex_direction_publish --scratch <외부_작업_경로>
```

세 명령에 동일한 보존 옵션을 적용한다. 기존 완성본과 같은 실행 ID가 나오면 그 완성본을 검증해 사용한다.
"""


def selected_comparisons(epochs, paired):
    rows = []
    for head in HEADS:
        one = epochs[epochs["head"].eq(head)]
        dev = one[(one.dataset == "calibration") & (one.target == .1)]
        selected = select_early_epoch(dev.to_dict("records"))
        if set(one.selected_early_epoch) != {selected}:
            raise ValueError("Selected checkpoint does not follow calibration-only rule")
        for (policy, target), table in one[one.dataset.eq("survface")].groupby(["policy", "target"]):
            base = table[(table.epoch == 40) & (table.variant == "raw")].iloc[0]
            early = table[(table.epoch == selected) & (table.variant == "raw")].iloc[0]
            split = table[(table.epoch == selected) & (table.variant == "raw_split372")].iloc[0]
            combined = table[(table.epoch == selected) & (table.variant == "top10_split372")].iloc[0]
            for role, candidate, ref in [("selected_minus_40", early, base),
                                         ("projected_minus_selected", combined, split)]:
                same = ("mated_count", "non_mated_count")
                if any(candidate[k] != ref[k] for k in same):
                    raise ValueError("Epoch comparison has mismatched test cohort")
                rows.append(dict(head=head, selected_early_epoch=selected, policy=policy, target=target,
                                 comparison=role, registered=int(candidate.mated_count), non_mated=int(candidate.non_mated_count),
                                 reference_tp=int(ref.true_positive_count), candidate_tp=int(candidate.true_positive_count),
                                 reference_fp=int(ref.false_positive_count), candidate_fp=int(candidate.false_positive_count),
                                 delta_tpir_pp=(candidate.tpir-ref.tpir)*100, delta_fpir_pp=(candidate.realized_fpir-ref.realized_fpir)*100))
    result = pd.DataFrame(rows).merge(paired, on=["head","selected_early_epoch","policy","target","comparison"],
                                      validate="one_to_one")
    if len(result) != len(rows) or (result.candidate_tp-result.reference_tp != result.gained-result.lost).any():
        raise ValueError("Paired Epoch counts do not reconcile")
    return result


def validate_tables(survface, pair, iso, epoch):
    base = ["dataset", "group", "fold", "head", "arm", "profile", "target", "stage"]
    for df, expected_folds in ((survface, 1), (pair, 50)):
        expected = len(HEADS)*len(ARMS)*len(PROFILES)*len(TARGETS)*len(STAGES)*expected_folds
        if len(df) != expected or df.duplicated(base).any():
            raise ValueError("Missing/duplicate Part A conditions")
        if (set(df["head"]) != set(HEADS) or set(df.arm) != set(ARMS) or set(df.profile) != PROFILES
                or set(df.target) != set(TARGETS) or set(df.stage) != set(STAGES)):
            raise ValueError("Unexpected Part A condition keys")
        applicable = ~(df.stage.eq("0-A") & df.profile.str.startswith("pq_"))
        valid = df.loc[applicable]
        if (not np.array_equal(applicable, df.applicable) or
                not np.allclose(valid.tp/valid.registered, valid.tp_rate) or
                not np.allclose(valid.fp/valid.non_mated, valid.fp_rate) or
                (valid.tp+valid.rank_fail+valid.threshold_fail != valid.registered).any() or
                (valid.target_met != (valid.fp/valid.non_mated <= valid.target)).any()):
            raise ValueError("Part A failed stage or denominator accounting")
    if set(zip(pair.dataset, pair.group, pair.fold)) != {(d,g,f) for d,gs in GROUPS.items() for g in gs for f in range(1,11)}:
        raise ValueError("Pair fold coverage mismatch")
    if not ((pair.registered == 300) & (pair.non_mated == 300)).all():
        raise ValueError("Pair fold denominator mismatch")
    if not ((survface.registered == 60423) & (survface.non_mated == 121736)).all():
        raise ValueError("SurvFace denominator mismatch")
    study = pd.concat([survface, pair], ignore_index=True)
    if set(map(tuple, study.loc[study.applicable, base].to_numpy())) != set(map(tuple, iso[base].to_numpy())):
        raise ValueError("ISO coverage differs from applicable stage coverage")
    match = iso.groupby(base[:-1]).matched_fp.nunique()
    if iso.duplicated(base).any() or not match.eq(1).all() or (iso.matched_fp > iso.requested_fp).any():
        raise ValueError("Invalid matched FP budget")
    if (len(epoch) != len(HEADS)*(len(EPOCHS)*3*len(TARGETS)+4*len(TARGETS))
            or epoch.duplicated(["head", "epoch", "variant", "dataset", "policy", "target"]).any()
            or set(epoch.epoch) != set(EPOCHS)):
        raise ValueError("Epoch grid mismatch")
    if (epoch.true_positive_count + epoch.rank_failure_count + epoch.threshold_failure_count != epoch.mated_count).any():
        raise ValueError("Epoch failure decomposition mismatch")


def baseline_counts(report, survface, pair, epochs):
    """Compare replayed references with original saved counts for each condition."""
    from research.experiments.facex_direction_calibration import verify_report_file

    methods = list(STAGES[2:])
    audit = []
    for head in HEADS:
        for dataset in ("survface","lfw","rfw"):
            alias = f"survface_{head}_resize_only_s8972"
            prior = pd.read_csv(verify_report_file(report, f"{alias}_{dataset}_metrics.csv"),
                                float_precision="round_trip")
            prior = prior.rename(columns={"compression_profile":"profile", "method":"stage"})
            current = (survface if dataset == "survface" else pair)
            current = current[(current.dataset == dataset) & (current["head"] == head)
                              & (current.arm == "raw_full744") & current.stage.isin(methods)]
            keys = ["profile","target","stage"]
            if dataset == "survface":
                prior = prior.rename(columns={"target_fpir":"target", "true_positive_count":"saved_tp",
                                              "false_positive_count":"saved_fp"})
            else:
                prior = prior.rename(columns={"target_fmr":"target", "true_accepts":"saved_tp", "false_accepts":"saved_fp"})
                keys += ["group","fold"]
            merge = current.merge(prior[keys+["saved_tp","saved_fp"]], on=keys, validate="one_to_one")
            if len(merge) != len(current):
                raise ValueError("Missing original baseline replay match")
            for r in merge.itertuples():
                audit.append(dict(dataset=dataset, head=head, group=r.group, fold=r.fold, profile=r.profile,
                                  target=r.target, reference="raw_full744_"+r.stage,
                                  delta_tp=int(r.tp-r.saved_tp), delta_fp=int(r.fp-r.saved_fp)))
            if dataset != "survface":
                continue
            prior = prior[(prior.profile == ORIGIN) & (prior.stage == "global_safe")].set_index("target")
            final = epochs[(epochs["head"] == head) & (epochs.dataset == "survface") & (epochs.epoch == 40)]
            for r in final.itertuples():
                base = prior.loc[r.target]
                tp = base.saved_tp if r.policy == "global_safe" else round(base.origin_test_roc_tpir_at_20*r.mated_count)
                fp = base.saved_fp if r.policy == "global_safe" else round(base.origin_test_roc_fpir*r.non_mated_count)
                audit.append(dict(dataset=dataset, head=head, group="all", fold=0, profile=ORIGIN,
                                  target=r.target, reference="epoch40_"+r.policy,
                                  delta_tp=int(r.true_positive_count-tp), delta_fp=int(r.false_positive_count-fp)))
    return pd.DataFrame(audit)


def provenance(report, scratch):
    import faiss
    import torch

    policy = runpy.run_path(str(FACEX / "fine-tune/modules/baseline_policy.py"))
    old = ROOT / "derived/uncalibrated_baseline" / SOURCE.name
    previous = read_json(old / "manifest.json")
    if sha256_file(old / "manifest.json") != (old / "COMPLETED").read_text().strip():
        raise ValueError("Existing baseline marker fails integrity")
    manifest_hashes = {name: sha256_file(old / name) for name in
                       ("manifest.json", "COMPLETED", "HOW_TO_READ.md", "uncalibrated_baseline.csv")}
    repo = Path(__file__).resolve().parents[2]
    commits = {name: subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
               for name, path in (("ronbun", repo), ("FaceX-Zoo", FACEX))}
    source = report["contract"]["inputs"]
    modules = {p.name: sha256_file(p) for p in Path(__file__).parent.glob("facex_direction_*.py")}
    receipts = {h: {k: v for k, v in read_json(scratch / f"epoch_{h}.json").items() if k not in ("rows", "paired")}
                for h in HEADS}
    return dict(commits=commits, source_report=dict(path=str(SOURCE), sha256=sha256_file(SOURCE/"run_manifest.json")),
                existing_derived=dict(path=str(old), files=manifest_hashes, status=previous.get("status")),
                input_code=source["identity"]["input_code"], face_x_training_sources=policy["code_fingerprints"](),
                input_caches={k:v for k,v in source["inputs"].items() if k.startswith("survface_")},
                pair_protocols=source["identity"]["pair_protocols"], quality=source["identity"]["quality"],
                quality_checkpoint_sha256=source["identity"]["quality_checkpoint_sha256"],
                epoch_checkpoints=receipts, modules=modules, seed=SEED,
                execution=read_json(scratch/"phase_execution.json") if (scratch/"phase_execution.json").is_file() else {},
                runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                             faiss=faiss.__version__, pandas=pd.__version__, numpy=np.__version__),
                gate=dict(fit_all_length_lt=GATE_ALL_MAX, fit_top_length_ge=GATE_TOP_MIN))


def quality_cost(report, scratch):
    """Measure the cached method's marginal runtime on fixed predecoded pixels."""
    import torch
    from research.fiqa.cr_fiqa import infer_cr_fiqa_scores, load_cr_fiqa

    source = report["contract"]["inputs"]["identity"]
    params = source["quality"]
    checkpoint = Path(params["checkpoint"])
    if not torch.cuda.is_available() or sha256_file(checkpoint) != source["quality_checkpoint_sha256"]:
        raise ValueError("CR-FIQA cost benchmark requires the original CUDA model")
    pixels = np.load(scratch / "epoch_pixels.npy", mmap_mode="r")
    indices = np.linspace(0, len(pixels)-1, 256, dtype=int)
    rgb = pixels[indices][..., ::-1].copy()
    model, _ = load_cr_fiqa(checkpoint, variant=params["variant"], device="cuda")
    infer_cr_fiqa_scores(model, rgb[:32], batch_size=16)
    durations = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = perf_counter()
        infer_cr_fiqa_scores(model, rgb, batch_size=16)
        torch.cuda.synchronize()
        durations.append(perf_counter()-start)
    wall = float(np.median(durations))
    return pd.DataFrame([dict(device=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                              cuda_runtime=torch.version.cuda, checkpoint_bytes=checkpoint.stat().st_size,
                              model_variant=params["variant"], score_bytes_per_image=4,
                              sample_images=len(rgb), batch_size=16, repetitions=len(durations),
                              median_seconds=wall, median_ms_per_image=1000*wall/len(rgb),
                              scope="predecoded RGB + preprocess + device transfer + inference + output; disk excluded")])


def publish(scratch, *, output_root=DESTINATION, keep_raw=KEEP_RAW_RESULTS):
    report = pinned_report()
    if any((scratch / f"{phase}.lock").exists() for phase in ("calibration", "epochs")):
        raise ValueError("Both producers must have exited before publication")
    def table(name):
        return pd.read_csv(scratch / (name+".csv"), float_precision="round_trip")

    survface, pair, iso = (table("partA_"+name) for name in ("survface", "pair", "iso"))
    epochs = table("partB_epoch_trajectory")
    validate_tables(survface, pair, iso, epochs)
    controls = table("partA_direction")
    duplicate = table("partA_duplicate")
    if len(controls) != 4 or len(duplicate) != 128:
        raise ValueError("Direction/duplicate sensitivity coverage mismatch")
    paired = pd.DataFrame([row for head in HEADS for row in read_json(scratch / f"epoch_{head}.json")["paired"]])
    audit = baseline_counts(report, survface, pair, epochs)
    data = {
        "partA_survface_summary.csv": survface,
        "partA_lfw_rfw_transfer.csv": pair_rollup(pair[pair.profile.eq(ORIGIN)]),
        "partA_iso_fp.csv": iso[iso.dataset.eq("survface")],
        "partB_epoch_trajectory.csv": epochs,
        "partB_selected_epoch.csv": selected_comparisons(epochs, paired),
        "partA_direction.csv": controls,
        "partA_duplicate_sensitivity.csv": duplicate,
        "partA_resources.csv": table("partA_resources"),
        "partA_baseline_differences.csv": audit[(audit.delta_tp != 0) | (audit.delta_fp != 0)],
        "partA_timing.csv": table("partA_timing").drop(columns="profile").groupby(
            ["head","transformed","dataset","stage"], as_index=False).seconds.max(),
    }
    data["partA_fiqa_resources.csv"] = quality_cost(report, scratch)
    for (dataset, group), folds in pair.groupby(["dataset", "group"]):
        data[f"partA_transfer_rollup_{dataset}_{group}.csv"] = pair_rollup(folds)
        for (head, profile), fold_rows in folds.groupby(["head","profile"]):
            key = f"{dataset}_{group}_{head}_{profile}"
            data[f"partA_transfer_{key}.csv"] = fold_rows
            data[f"partA_isofp_{key}.csv"] = iso[
                (iso.dataset == dataset) & (iso.group == group) & (iso["head"] == head) & (iso.profile == profile)]
    inputs = provenance(report, scratch)
    uid = "direction-" + canonical_sha256(dict(inputs=inputs, keep_raw_results=keep_raw))[:20]
    output_root.mkdir(parents=True, exist_ok=True)
    dest = output_root / uid
    with artifact_lock(dest):
        if dest.exists():
            raise FileExistsError(dest)
        work = Path(tempfile.mkdtemp(prefix=f".{uid}.", dir=output_root))
        for name, frame in data.items():
            path = work / name
            frame.to_csv(path, index=False, float_format="%.17g")
            if len(pd.read_csv(path)) != len(frame):
                raise ValueError(f"Failed summary round trip: {name}")
        (work / "HOW_TO_READ.md").write_text(GUIDE, encoding="utf-8")
        if keep_raw:
            shutil.copytree(scratch / "raw", work / "raw")
            shutil.copytree(scratch / "codecs", work / "raw/codecs")
        files = {}
        for path in sorted(work.rglob("*")):
            if path.is_file():
                nbytes = path.stat().st_size
                name = path.relative_to(work).as_posix()
                files[name] = dict(bytes=nbytes, sha256=sha256_file(path),
                                   estimated_text_tokens=math.ceil(nbytes/3) if not name.startswith("raw/") else None)
        priority = ["HOW_TO_READ.md", "partA_direction.csv", "partA_survface_summary.csv",
                    "partA_lfw_rfw_transfer.csv", "partA_iso_fp.csv", "partB_selected_epoch.csv", "partB_epoch_trajectory.csv"]
        write_json(work / "manifest.json", dict(status="completed", run_uid=uid,
            kst=datetime.now(timezone(timedelta(hours=9))).isoformat(), keep_raw_results=keep_raw,
            sources=inputs, formal_fpir_guarantee=False,
            counts=dict(survface=len(survface), pair_folds=len(pair), iso_fp=len(iso), epoch=len(epochs),
                        baseline_replayed=len(audit), baseline_count_differences=int(((audit.delta_tp != 0) | (audit.delta_fp != 0)).sum())),
            files=files, recommended_upload_order=[*priority,*[k for k in files if k not in priority and not k.startswith("raw/")]]))
        (work / "COMPLETED").write_text(sha256_file(work / "manifest.json")+"\n", encoding="utf-8")
        os.rename(work, dest)
    return dest


def verify_completed(path):
    obj = read_json(path / "manifest.json")
    if (obj["status"] != "completed" or obj["run_uid"] != path.name or
            (path / "COMPLETED").read_text().strip() != sha256_file(path/"manifest.json")):
        raise ValueError("Published manifest marker mismatch")
    actual_files = {f.relative_to(path).as_posix() for f in path.rglob("*") if f.is_file()}
    if actual_files != {*obj["files"], "manifest.json", "COMPLETED"}:
        raise ValueError("Published file inventory mismatch")
    for name, expected in obj["files"].items():
        item = path / name
        if item.stat().st_size != expected["bytes"] or sha256_file(item) != expected["sha256"]:
            raise ValueError(f"Published file digest mismatch: {name}")
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--keep-raw-results", action="store_true", default=KEEP_RAW_RESULTS)
    args = parser.parse_args()
    destination = publish(args.scratch, keep_raw=args.keep_raw_results)
    verify_completed(destination)
    print(destination)


if __name__ == "__main__":
    main()
