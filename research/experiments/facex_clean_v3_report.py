"""Report verified Stage 2 evidence and clean only this run's scratch."""

import argparse
import hashlib
import runpy
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from research.experiments.facex_clean_v3_transfer import (
    OLD_STUDY, OUTPUT_ROOT, REFERENCE_ARM, TRAINING_ROOT, require_equal, sealed_inventory,
)
from research.experiments.facex_direction_publish import verify_completed
from research.experiments.facex_direction_study import FACEX, HEADS, SOURCE, pinned_report, read_json
from research.runtime.hashing import sha256_file


REPO = Path(__file__).resolve().parents[2]
HEAD = dict(adaface="AdaFace",arcface="ArcFace",cosface="CosFace",magface="MagFace")


def verify_git_lineage(start_commits):
    lineage = {}
    for root, start in start_commits.items():
        git = ["git", "-C", root]
        current = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        ancestry = subprocess.run([*git, "merge-base", "--is-ancestor", start, current], check=False)
        if ancestry.returncode != 0:
            raise ValueError(f"Git HEAD does not descend from the frozen commit: {root}")
        lineage[Path(root).name] = (start, current)
    return lineage


def integrity(bundle):
    manifest = verify_completed(bundle)
    source = pinned_report()
    begin = read_json(TRAINING_ROOT/"protected_sources_before.json")
    if begin["input_fingerprints"]!=source["contract"]["science"] or len(begin["input_fingerprints"])!=129:
        raise ValueError("The 129 protected FaceX input fingerprints changed")
    require_equal(SOURCE/"run_manifest.json",begin["prior_main_manifest_sha256"])
    for name,checksum in source["files"].items():
        require_equal(SOURCE/name,checksum)
    require_equal(OLD_STUDY/"manifest.json",begin["first_stage_manifest_sha256"])
    previous = verify_completed(OLD_STUDY)
    parent = Path("F:/models/facex/clean_ucface/clean_mfn1024_s8972_v3/parent/epoch_24_b12c419fc0a7.pt")
    require_equal(parent,begin["parent_sha256"])
    require_equal(FACEX/"fine-tune/modules/clean_training.py",begin["clean_training_sha256"])
    policy = runpy.run_path(str(FACEX/"fine-tune/modules/baseline_policy.py"))
    if policy["code_fingerprints"]()!=begin["face_x_sources"]:
        raise ValueError("Protected FaceX-Zoo training code changed")
    for key,checksum in begin["prior_files"].items():
        path = Path(key)
        if path.name=="20261211.md" and path.parent.name=="architect":
            prefix = path.read_bytes()[:begin["architect_prefix_bytes"]]
            if hashlib.sha256(prefix).hexdigest()!=checksum:
                raise ValueError("A prior architecture section was changed")
        else:
            require_equal(path,checksum)
    for key,checksum in begin["paper_table1_files"].items():
        require_equal(Path(key),checksum)
    lineage = verify_git_lineage(begin["git_heads"])
    return manifest,dict(input_fingerprints=129,main_artifacts=len(source["files"]),
                         first_stage_artifacts=len(previous["files"]),
                         protected_training_sources=len(begin["face_x_sources"]),
                         paper_table1_artifacts=len(begin["paper_table1_files"]),git_lineage=lineage)


def table(columns, rows, text_columns=1):
    header="| "+" | ".join(columns)+" |"
    rule="| "+" | ".join(["---"]*text_columns+["---:"]*(len(columns)-text_columns))+" |"
    return "\n".join([header,rule,*["| "+" | ".join(map(str,r))+" |" for r in rows]])


def rate(n):
    return f"{100*n:.2f}"


def limit_result(value):
    return "충족" if value else "초과"


def development_baseline_table(trajectory):
    baseline = trajectory.query("arm=='C0_clean_v3_baseline' and target==.10")
    keys = ["head","epoch"]
    raw = baseline[baseline.variant.eq("raw")]
    gated = baseline[baseline.variant.eq("auto_gate")]
    columns = ["tpir","realized_fpir","rank_fail","threshold_fail","transformed"]
    matched = raw.merge(gated[keys+columns],on=keys,suffixes=("","_gated"),validate="one_to_one")
    expected = {(head,epoch) for head in ("adaface","magface") for epoch in (1,3,4,5,10,20,40)}
    if len(raw)!=len(expected) or len(gated)!=len(expected) or set(matched[keys].itertuples(index=False,name=None))!=expected:
        raise ValueError("The fixed development baseline checkpoints are incomplete")
    return table([
        "모델","Epoch","방향 적합 상위 10% 길이","방향 제거","원본 TPIR (%)","원본 FPIR (%)",
        "자동 게이트 TPIR (%)","자동 게이트 FPIR (%)","순위 실패","임계값 실패",
    ],[
        (HEAD[r.head],r.epoch,f"{r.direction_fit_top10_length:.3f}","적용" if r.transformed_gated else "미적용",
         rate(r.tpir),rate(r.realized_fpir),rate(r.tpir_gated),rate(r.realized_fpir_gated),
         f"{r.rank_fail} → {r.rank_fail_gated}",f"{r.threshold_fail} → {r.threshold_fail_gated}")
        for r in matched.sort_values(keys).itertuples()
    ],4)


def render(bundle,manifest,verified):
    def read(name):
        return pd.read_csv(bundle/(name+".csv"),float_precision="round_trip")

    decision = read_json(bundle/"promotion_decision.json")
    lineage = read_json(bundle/"lineage_and_direction.json")
    gates = read("promotion_gate")
    raw_roc = read("origin_direction_vs_prior").query("target==.10")
    ops = read("survface_operating")
    old = read("survface_vs_prior")
    iso = read("survface_fbcc_vs_const_iso_fp")
    comp = read("survface_vs_new_c0")
    transfer = read("transfer_origin_summary")
    promotions = decision["promoted"]
    result = (
        f"개발 게이트를 통과한 레시피 중 {', '.join(x['arm'] for x in promotions)}를 고정해 확장했다."
        if promotions else "개발 게이트를 통과한 개선 레시피가 없어, 지시문에 따라 C0 4개 헤드만 본 학습했다."
    )
    best_gate = (gates.sort_values(["passed","tpir","realized_fpir"],ascending=[False,False,True])
                 .groupby(["arm","head"],sort=False).head(1))
    gate_table = table(["모델","대조","Epoch","TPIR (%)","실제 FPIR (%)","C0 대비 95% 구간 (%p)","판정"],[
        (HEAD[x.head],x.arm.replace("_"," "),x.epoch,rate(x.tpir),rate(x.realized_fpir),
         f"[{x.ci_low_pp:+.2f}, {x.ci_high_pp:+.2f}]","통과" if x.passed else "미통과")
        for x in best_gate.itertuples()],2)
    trajectory_table = development_baseline_table(read("development_trajectory"))
    origin_table = table(["학습 조건","모델","구형 TPIR (%)","clean_v3 TPIR (%)","구형 상위 10% 길이","clean_v3 상위 10% 길이"],[
        (x.model_arm,HEAD[x.model_head],rate(x.tpir_old),rate(x.tpir),
         f"{x.unknown_top10_length_old:.3f}",f"{x.unknown_top10_length:.3f}")
        for x in raw_roc.itertuples()],2)
    arc = next(r for r in lineage["evaluation"] if r["model_arm"]==REFERENCE_ARM and r["model_head"]=="arcface")
    arc_table = table(["Epoch","공식 미등록 전체 길이","방향 적합 전체 길이","방향 적합 상위 10% 길이"],[
        (row["epoch"],f"{row['test_unknown_mean_length']:.3f}",f"{row['fit_all_length']:.3f}",f"{row['fit_top_length']:.3f}")
        for row in [*arc["arcface_early"],{"epoch":40,**arc["gate"]}]])
    old_arc = pd.read_csv(OLD_STUDY/"partB_epoch_trajectory.csv",float_precision="round_trip")
    old_arc_1 = old_arc.query("head=='arcface' and epoch==1 and dataset=='survface' and policy=='roc' and target==.1 and variant=='raw'").iloc[0]
    late = old.query("target==.10 and arm=='auto_gate_split372' and stage=='continuous_fiqa' and profile in ['pq_1024_m64_b8','pq_1024_m32_b8']")
    pq_table = table(["학습 조건","모델","코드 바이트","구형 FPIR (%)","clean_v3 FPIR (%)","차이 (%p)","clean_v3 TPIR (%)","목표"],[
        (r.model_arm,HEAD[r.head],r.profile.split("_m")[1].split("_")[0],rate(r.fp_rate_old),rate(r.fp_rate),
         f"{100*(r.fp_rate-r.fp_rate_old):+.2f}",rate(r.tp_rate),limit_result(r.target_met)) for r in late.itertuples()],2)
    pq_counts = late.assign(old_over=late.fp_rate_old.gt(.10),new_over=late.fp_rate.gt(.10),
                            resolved=late.fp_rate_old.gt(.10)&late.fp_rate.le(.10))
    pq_counts = pq_counts.groupby("model_arm").agg(
        n=("profile","size"),old_over=("old_over","sum"),new_over=("new_over","sum"),resolved=("resolved","sum"))
    pq_overview = " ".join(f"`{arm}`의 초과 건은 {r.old_over}/{r.n} → {r.new_over}/{r.n}개 조건이며, "
                           f"기존 초과 중 {r.resolved}개가 목표를 충족했다." for arm,r in pq_counts.iterrows())
    stages = ops.query("stage in ['continuous_fiqa','continuous_const']")
    keys = ["model_arm","head","arm","profile","target"]
    fpir = stages.pivot(index=keys,columns="stage",values=["tp_rate","fp_rate"])
    has_gain = ((fpir.tp_rate.continuous_fiqa>fpir.tp_rate.continuous_const)
                & (fpir.fp_rate.continuous_fiqa<=fpir.index.get_level_values("target"))
                & (fpir.fp_rate.continuous_const<=fpir.index.get_level_values("target")))
    op_wins=has_gain.rename("wins").reset_index().groupby(["model_arm","arm","target"]).wins.agg(["sum","size"])
    iso["wins"] = iso.fiqa_delta_tpir_pp>0
    iso_wins=iso.groupby(["model_arm","arm","target"]).wins.agg(["sum","size"])
    fbcc_table=table(["학습 조건","표현","목표 FPIR","운영 TPIR 상승 및 양쪽 목표 충족","동등 오탐 TPIR 상승"],[
        (a,b,f"{t:.0%}",f"{int(v['sum'])}/{int(v['size'])}",
         f"{int(iso_wins.loc[(a,b,t),'sum'])}/{int(iso_wins.loc[(a,b,t),'size'])}")
        for (a,b,t),v in op_wins.iterrows()],2)
    op_details = pd.DataFrame(dict(
        op_gain_pp=100*(fpir.tp_rate.continuous_fiqa-fpir.tp_rate.continuous_const),
        const_fpir=fpir.fp_rate.continuous_const,fbcc_fpir=fpir.fp_rate.continuous_fiqa,op_win=has_gain,
    ))
    intervals = stages[stages.stage.eq("continuous_fiqa")][keys+["delta_vs_const_low","delta_vs_const_high"]]
    fbcc_details = (op_details.reset_index()
                    .merge(iso[keys+["fiqa_delta_tpir_pp"]],on=keys,validate="one_to_one")
                    .merge(intervals,on=keys,validate="one_to_one"))
    if len(fbcc_details)!=len(op_details) or fbcc_details[["delta_vs_const_low","delta_vs_const_high"]].isna().any().any():
        raise ValueError("FBCC operating and matched-FP conditions do not align")
    joint = fbcc_details.query("target==.10 and op_win and fiqa_delta_tpir_pp>0")
    fbcc_joint = table(["학습 조건","모델","표현","코덱","운영 TPIR 차이 (%p)","운영 차이 95% 구간 (%p)",
                        "const FPIR (%)","FBCC FPIR (%)","동등 오탐 TPIR 차이 (%p)"],[
        (r.model_arm,HEAD[r.head],r.arm,r.profile,f"{r.op_gain_pp:+.2f}",
         f"[{100*r.delta_vs_const_low:+.2f}, {100*r.delta_vs_const_high:+.2f}]",rate(r.const_fpir),
         rate(r.fbcc_fpir),f"{r.fiqa_delta_tpir_pp:+.2f}") for r in joint.itertuples()],4)
    if joint.empty:
        fbcc_joint = "목표 FPIR 10%에서 운영점과 동등 오탐 진단 모두에서 TPIR이 증가한 조건은 0개였다."
    lfw = transfer.query("model_arm==@REFERENCE_ARM and target==.10 and stage=='continuous_fiqa'")
    transfer_table=table(["데이터 그룹","모델","표현","TAR (%)","실제 FMR (%)","초과 fold","최대 FMR (%)"],[
        (f"{r.dataset.upper()} {r.group}",HEAD[r.head],r.arm,rate(r.tp_rate),rate(r.fp_rate),int(r.exceeded_folds),
         rate(r.max_fold_fmr)) for r in lfw.itertuples()],3)
    geo = manifest["pfld_by_long_side_px"]
    geo_table=table(["집단","원본 긴 변 (px)","이미지","정렬","폴백","정렬률 (%)","폴백률 (%)"],[
        (label,group,v["images"],v["aligned"],v["fallback"],rate(v["align_rate"]),rate(v["fallback_rate"]))
        for stage,label in (("stage1_train","개발 학습"),("stage1_dev","개발 평가"))
        for group in ("all","<16","16–23","24–31",">=32") for v in [geo[stage][group]]],2)
    counts = manifest["counts"]
    tests = read_json(bundle/"test_receipts.json")
    passing_tests = sum(row["passing_tests"] for row in tests["commands"])
    recovery_notes = []
    for key,phase in (("development_restarts","개발 학습"),("full_training_restarts","본 학습")):
        for name in manifest.get("contract",{}).get(key,{}):
            receipt = read_json(bundle/name)
            resumed_at = datetime.fromisoformat(receipt["resumed_at"]).astimezone(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M")
            recovery_notes.append(f"{resumed_at} KST에 {phase}을 Epoch {receipt['checkpoint_epoch']} 저장 지점에서 재개했다. "
                                  f"재개 시점, 체크포인트 SHA-256, 프로세스 기록은 [재개 기록]({(bundle/name).as_posix()})에 있다.")
    recovery_summary = "\n\n".join(recovery_notes)
    raw_operating = comp.query("arm=='raw_split372' and profile=='origin_1024' and target==.10 and stage=='global_safe'")
    prior = old.query("arm=='raw_split372' and profile=='origin_1024' and target==.10 and stage=='global_safe'")
    paired = raw_operating.merge(prior[["model_arm","head","tp_rate_old","fp_rate_old"]],
                                 on=["model_arm","head"],validate="one_to_one")
    if len(paired)!=len(raw_roc) or len(paired)!=len(HEADS)*(1+len(promotions)):
        raise ValueError("Raw Origin comparison must cover every trained model")
    operating_table = table(["학습 조건","모델","구형 TPIR / FPIR (%)","신규 TPIR / FPIR (%)",
                             "구형 대비 TPIR (%p)","신규 C0 대비 TPIR (%p)","신규 FPIR 목표"],[
        (r.model_arm,HEAD[r.head],f"{rate(r.tp_rate_old)} / {rate(r.fp_rate_old)}",
         f"{rate(r.tp_rate)} / {rate(r.fp_rate)}",f"{100*(r.tp_rate-r.tp_rate_old):+.2f}",
         f"{r.delta_tp_rate_pp:+.2f}",limit_result(r.target_met))
        for r in paired.itertuples()],2)
    gains = raw_operating[raw_operating.model_arm!=REFERENCE_ARM]
    if gains.empty:
        gain_note = "새 C0와의 본 학습 개선 팔 비교는 게이트 결과에 따라 해당 없음이다."
    else:
        gain_note = (f"새 C0 대비 승격 팔의 원본 Origin Global-safe TPIR 차이는 "
                     f"{gains.delta_tp_rate_pp.min():+.2f}–{gains.delta_tp_rate_pp.max():+.2f}%p였다. 실제 FPIR과 함께 읽는다.")
    begin = datetime.now(ZoneInfo("Asia/Seoul"))
    return f"""# SurvFace clean_v3 전이학습 개선 및 압축·FBCC 대조

{begin:%Y-%m-%d} KST · `{manifest['run_uid']}` · 4,255명 calibration study

{result} 개발 단계의 전이학습에는 3,487명을 사용했고, 등록·미등록 개발 신원 768명은 이 단계에서 홀드아웃했다. 후보를 확정한 뒤 본 학습에는 이 768명을 포함한 FR 허용 풀 4,255명을 사용했다. 공식 시험 집단을 Epoch나 전처리 선택에 사용하지 않았다.

## 개발 게이트와 적용 조건

방향, 경계 fit, safety, 실제 FPIR 측정에는 미등록 개발 128명씩을 사용했다. 결과는 등록 질의 1,536건, 미등록 평가 질의 1,024건 기준이다. 10% 목표 충족, 같은 헤드·표현의 C0 Epoch 40 대비 짝지은 구간 하한 0 초과, 원본 전체 방향 길이 0.50 미만 및 종료점까지 유한 손실을 요구했다. 아래에는 각 헤드·팔의 대표 판정을 보였으며, 전체 원본·자동 게이트 결과와 결합 팔 적용 여부는 개발 CSV에 있다.

{gate_table}

### 초기 학습과 방향 제거의 관계

같은 개발 질의에 대한 C0의 사전 지정 Epoch별 결과다. 목표 FPIR은 10%다. 순위 실패는 정답이 Top-20에 들지 못한 건수이며, 임계값 실패는 정답이 Top-20에 들었지만 임계값을 통과하지 못한 건수다. 화살표는 원본에서 자동 게이트로 바꿨을 때의 건수 변화를 나타낸다.

{trajectory_table}

### PFLD 유효성 및 폴백

눈 간격·수직 순서·유사변환 스케일·경계 검사를 통과한 경우에만 정렬했다. 아래 유효성 비율은 얼굴 인식 성공률과 별개다. 종횡비 보존 중앙 패딩이 결정론적 폴백이다. 훈련·개발 전체와 해상도 구간별 수치는 별도 JSON에 있다. B3의 학습 전용 다운샘플·Gaussian blur는 도메인 격차 완화 개입이며 UCFace Table I 재현 설정에서 제외한다.

{geo_table}

## 구형 대비 원본 Origin 저오탐 성능

공식 시험의 비압축 ROC, 목표 FPIR 10%에서 계산한 기술 비교다. 등록 질의 60,423건과 미등록 121,736건을 사용했다. 상위 10% 길이는 최고 점수가 높은 미등록 단위 임베딩의 평균 방향 길이다. 표는 원본 표현끼리 비교한다. 구형과 clean_v3 C0에는 Parent와 미세조정 레시피 차이가 함께 있으므로 Parent 단독 효과는 이 비교에서 분리할 수 없다. {gain_note}

{origin_table}

### 보정 단계에서 고정한 임계값의 공식 시험 결과

방향을 제거하지 않은 Origin에서 1차와 같은 372명 적합 및 320명 safety 분할로 Global-safe 임계값을 정했다. 각 모델의 실제 FPIR과 함께 TPIR@20을 표시했다. 목표 10%를 넘은 조건의 성능 상승은 목표를 지킨 개선으로 해석할 수 없다.

{operating_table}

### ArcFace의 초기 전역 집중

구형 ArcFace의 Epoch 1 공식 미등록 전체 방향 길이는 {old_arc_1.unknown_all_length:.3f}였다. 아래는 같은 공식 역할에 대한 clean_v3 ArcFace C0의 고정 Epoch 진단이다. 0으로 동결한 출력 BN bias를 포함한 clean_v3 레시피 전체의 관측이며, 이 변수의 독립 효과는 추정하지 않았다.

{arc_table}

## 고압축과 FBCC

목표 FPIR 10%, 자동 게이트 팔에서 FBCC 적용 후 관측한 시험 운영점이다. 1차와 동일한 372명 임계값 보정 구조를 사용했다. {pq_overview} 자동 게이트가 선택한 원본·투영 여부는 해시 번들의 방향 기록에서 확인할 수 있다.

{pq_table}

아래는 4개 헤드 × 5개 표현 중 FBCC가 const보다 TPIR을 높인 조건 수다. 운영점 열은 두 방식 모두 오탐 목표를 충족한 경우만 센다. Iso-FP는 시험 잔차 경계를 움직여 동일 오탐 건수를 비교한 별도 진단이다. 두 결과에서 어느 조건이 개선됐는지는 CSV의 모델·프로파일별 건수와 %p로 확인한다.

{fbcc_table}

### 목표 FPIR 10%에서 두 비교 모두 TPIR이 상승한 조건

운영점 95% 구간은 동일 시험 등록 신원을 짝지어 재표집한 결과다. 구간이 0을 포함하면 이 코호트에서 관측된 상승의 불확실성이 남는다.

{fbcc_joint}

## LFW·RFW 전이

아래는 C0의 Origin FBCC에서 목표 FMR 10%의 전이 결과다. RFW는 그룹별 공식 10 fold이고 LFW도 공식 10 fold다. 전체 압축 표현·승격 조건·동등 오탐 결과는 별도 표로 게시했다.

{transfer_table}

## 재현 범위와 확인 결과

개발 선별에서는 등록·미등록 개발 신원 모두를 SurvFace FR 학습에서 제외했다. 고정 공식 보정의 미등록 1,064명도 4,255명 FR 학습에서 제외했다. 공식 보정 갤러리·등록 질의는 기존 프로토콜에 따라 FR 학습 신원이다. 이미 관찰된 공식 시험에서 평가했으며 동일 바이트 및 Parent 사전학습 신원 중복의 기존 한계가 남는다. 보고된 FPIR/FMR은 이 코호트에서 관측한 값이다.

공식 운영점 {counts['operating']:,}행, Iso-FP {counts['iso']:,}행, Origin ROC {counts['roc']:,}행을 검산했다. 두 저장소의 대상 테스트 {passing_tests}개가 통과했다. 코드·가중치 보호 지문 {verified['input_fingerprints']}개와 1차 집계 {verified['first_stage_artifacts']}개 파일, 기존 본실험 {verified['main_artifacts']}개 파일을 대조했다. 가중치·재현 코드북·임계값의 적용 경계와 비용은 번들의 출처 기록과 해시에서 확인한다.

{recovery_summary}

실험 시작과 최종 검증 시점의 Git 커밋은 {', '.join(f'{repo} `{start}` → `{current}`' for repo, (start, current) in verified['git_lineage'].items())}이다.

[실험 번들]({bundle.as_posix()}) · [읽는 순서]({(bundle/'HOW_TO_READ.md').as_posix()}) · [검증 manifest]({(bundle/'manifest.json').as_posix()})
"""


def finalize_scratch(bundle):
    manifest = verify_completed(bundle)
    if manifest["keep_raw_results"]:
        return
    models,_ = sealed_inventory()
    if len(models)*51*2*5*5*4 != manifest["counts"]["operating"]:
        raise ValueError("Refusing cleanup without complete evaluation coverage")
    root = TRAINING_ROOT.resolve(strict=True)
    parent = Path("F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1").resolve(strict=True)
    if root.parent!=parent or root.name!="clean-v3-controls-s8972-v1":
        raise ValueError("Training scratch is outside the managed run")
    if any((root/name).exists() for name in ("development.lock","full.lock")):
        raise ValueError("A training producer is still active")
    for name in ("development","full_training","geometry"):
        candidate = root/name
        if candidate.exists() and candidate.resolve().parent==root and not candidate.is_symlink():
            shutil.rmtree(candidate)
    receipt = root/"RAW_RETENTION_COMPLETE.json"
    from research.experiments.facex_inputs import write_json

    if not receipt.exists():
        write_json(receipt,dict(keep_raw_results=False,bundle=bundle.name,
                               bundle_manifest_sha256=sha256_file(bundle/"manifest.json"),
                               removed=["development","full_training","geometry"],
                               retained=["exports","development_results","inventory.json"]))


def record_completion(bundle, report, manifest, checks):
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    architecture = REPO/"architect"/f"{now:%Y%m%d}.md"
    title = f"## {now:%H:%M} KST · SurvFace clean_v3 2차 실험 결과 검증"
    token = f"`{manifest['run_uid']}`"
    if architecture.exists() and token in architecture.read_text(encoding="utf-8"):
        return
    counts = manifest["counts"]
    header = "" if architecture.exists() else f"# {now:%Y-%m-%d} KST · SurvFace clean_v3 실험\n"
    with architecture.open("a", encoding="utf-8") as stream:
        stream.write(f"{header}\n{title}\n\n"
                     f"상태는 검증됨이다. {token}에서 운영점 {counts['operating']:,}행과 "
                     f"Iso-FP {counts['iso']:,}행을 게시했다. 기존 입력 지문 {checks['input_fingerprints']}개와 "
                     f"완료 결과의 파일 해시를 대조했다. 두 단계의 학습 신원 경계와 "
                     f"대조 조건은 [종합 보고서]({report.resolve().as_posix()})와 "
                     f"[완료 번들]({(bundle/'manifest.json').as_posix()})에 있다.\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    target=args.bundle.resolve(strict=True)
    if target.parent!=OUTPUT_ROOT.resolve(strict=True):
        raise ValueError("Report requires a completed clean_v3 transfer study")
    manifest,checks=integrity(target)
    text=render(target,manifest,checks)
    date=datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d")
    report=args.report
    if report is None:
        name=f"SurvFace_clean_v3_전이학습개선_및_압축FBCC_대조보고서_{date}"
        version=1
        while (REPO/"publish"/f"{name}_v{version}.md").exists():
            version+=1
        report=REPO/"publish"/f"{name}_v{version}.md"
    with report.open("x",encoding="utf-8") as stream:
        stream.write(text)
    finalize_scratch(target)
    record_completion(target,report,manifest,checks)
    print(report)


if __name__=="__main__":
    main()
