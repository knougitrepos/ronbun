"""Evaluate sealed FaceX clean_v3 exports without modifying existing run inputs."""

import argparse
import hashlib
import itertools
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

import cv2
import faiss
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from research.embeddings.pytorch.facex_backbone import FaceXMobileFaceNet
from research.experiments.facex_direction_calibration import (
    ORIGIN, pair_rollup, pair_rows, survface_frames, survface_rows,
)
from research.experiments.facex_direction_publish import GROUPS, PROFILES, STAGES, verify_completed
from research.experiments.facex_direction_study import (
    HEADS, SEED, SOURCE, TARGETS, cut, direction_for, estimate_direction, input_path, origin_point, pinned_report,
    project, read_json, split_ids,
)
from research.experiments.facex_inputs import write_json
from research.experiments.facex_workflow import fit_codecs
from research.fiqa.cr_fiqa import infer_cr_fiqa_scores, load_cr_fiqa
from research.protocols.facex_handoff import load_pair_dataset
from research.runtime.hashing import canonical_sha256, sha256_file
from research.runtime.storage import artifact_lock


KEEP_RAW_RESULTS = False
FACEX_SOURCE = Path("F:/FaceX-Zoo/fine-tune")
TRAINING_ROOT = Path("F:/models/facex/diagnostics/survface_clean_v3_transfer_controls_v1/clean-v3-controls-s8972-v1")
OUTPUT_ROOT = Path("F:/ronbun_results/facex_workflow/derived/clean_v3_transfer_study_v1")
OLD_STUDY = OUTPUT_ROOT.parent / "direction_and_early_epoch_v1/direction-fdc229c6bb44e09fff3a"
REFERENCE_ARM = "C0_clean_v3_40ep"
REPRESENTATIONS = ("raw_split372", "auto_gate_split372")
DATASETS = ("survface", "lfw", "rfw")
PARENT_HASH = "d742f2e2c128ec7d8727f78550ee927a2a0eaad710115a55abd43a64aa24da0c"
ROLES_HASH = "be171ed212db0c8115230a91d80df9db3a93cd5ea017218626cbc37dcd8dce4c"


def face_geometry_module():
    sys.path.insert(0,str(FACEX_SOURCE))
    try:
        from modules import survface_clean_v3_controls
        return survface_clean_v3_controls
    finally:
        sys.path.remove(str(FACEX_SOURCE))


def require_equal(path,digest):
    if not path.is_file() or sha256_file(path)!=digest:
        raise ValueError(f"Hash verification failed: {path}")


def sealed_inventory():
    folder = TRAINING_ROOT
    path = folder/"inventory.json"
    require_equal(path,(folder/"FULL_TRAINING_COMPLETED").read_text().strip())
    contract = read_json(path)
    selection = folder/"development_results/promotion_decision.json"
    require_equal(selection,contract["selection_sha256"])
    require_equal(folder/"full_training_plan.json",contract["full_training_plan_sha256"])
    dev = folder/"development_results"
    require_equal(dev/"manifest.json",(dev/"COMPLETED").read_text().strip())
    dev_manifest = read_json(dev/"manifest.json")
    for plan in ("development_plan", "promotion_plan"):
        require_equal(folder/f"{plan}.json",dev_manifest[f"{plan}_sha256"])
    for name,meta in dev_manifest["files"].items():
        require_equal(dev/name,meta["sha256"])
    decision = read_json(selection)
    expected = {row["arm"]:row for row in [decision["baseline"],*decision["promoted"]]}
    models = contract["models"]
    if (contract["status"]!="completed" or len(models)!=len(expected)*len(HEADS)
            or {(m["arm"],m["head"]) for m in models}!=set(itertools.product(expected,HEADS))):
        raise ValueError("The sealed training matrix is incomplete")
    for model in models:
        lineage = expected[model["arm"]]
        source = Path(model["path"]).resolve()
        if source != (folder/"exports"/model["arm"]/model["head"]).resolve():
            raise ValueError("Export is outside the assigned output directory")
        require_equal(source/"export.json",(source/"COMPLETED").read_text().strip())
        saved = read_json(source/"export.json")
        if (any(model.get(k)!=v for k,v in saved.items())
                or saved["parent_sha256"]!=PARENT_HASH or saved["roles_sha256"]!=ROLES_HASH
                or (saved["classes"],saved["images"])!=(4255,176205)
                or saved["epoch"]!=lineage["epoch"] or saved["config"]!=lineage["training_config"]):
            raise ValueError("Export differs from the lockstep training contract")
        require_equal(source/"backbone.pt",saved["weights_sha256"])
    return models,decision


def official_inputs(report):
    result = {}
    config = report["contract"]["config"]
    for dataset in DATASETS:
        folder,uid = input_path(report,"adaface",dataset)
        m = read_json(folder/"manifest.json")
        if (not (folder/"COMPLETED").is_file() or m["status"]!="completed" or m["model_uid"]!=uid):
            raise ValueError("Input source does not have a validated completion")
        for item in ("population.csv","image_hashes.jsonl","quality.npy"):
            require_equal(folder/item,m["files"][item])
        pop = pd.read_csv(folder/"population.csv",dtype=str,keep_default_na=False)
        with (folder/"image_hashes.jsonl").open(encoding="utf-8") as stream:
            import json
            ledger = [json.loads(line) for line in stream]
        if [x["image_id"] for x in ledger]!=pop.image_id.to_list():
            raise ValueError("Pinned source image ledger is misaligned")
        pairs = None
        if dataset=="survface":
            roles = ("calibration_fit","calibration_safety")
            for role,count,identities in zip(roles,(33754,10929),(744,320),strict=True):
                sub = pop[pop.role.eq(role)]
                if (len(sub)!=count or sub.identity_id.nunique()!=identities or not sub.fr_train.eq("0").all()):
                    raise ValueError(f"The official holdout role is no longer valid: {role}")
            direction, threshold = split_ids(pop)
            if any(pop.loc[mask,"identity_id"].nunique()!=372 for mask in (direction,threshold)):
                raise ValueError("The official threshold/direction split does not have 372+372 identities")
        else:
            pair_config = config["pairs"][dataset]
            meta = pair_config["pair_preprocessing"]
            require_equal(Path(meta["report"]),meta["report_sha256"])
            _, pairs = load_pair_dataset(config["project_root"],pair_config,dataset)
            digest = canonical_sha256(pairs.fillna("").astype(str).to_dict("records"))
            if digest!=report["contract"]["inputs"]["identity"]["pair_protocols"][dataset]:
                raise ValueError("Pinned pairs or folds changed")
        result[dataset] = (pop,folder,ledger,pairs)
    return result


def read_pixels(path,expected):
    path = Path(path)
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest()!=expected:
        raise ValueError(f"Pinned image bytes changed: {path}")
    image = cv2.imdecode(np.frombuffer(blob,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Official input failed to decode: {path}")
    return image


def prepare_pixels(dataset,policy,pop,folder,ledger,scratch,report,batch=128):
    geometry = policy if dataset=="survface" else "pinned_aligned"
    obj = face_geometry_module() if geometry!="pinned_aligned" else None
    output = scratch/"pixels"/f"{dataset}_{geometry}"
    output.mkdir(parents=True,exist_ok=True)
    pixels_path,quality_path = output/"pixels.npy",output/"quality.npy"
    receipt = output/"receipt.json"
    plan = dict(geometry=geometry,population=sha256_file(folder/"population.csv"),
                image_ledger=sha256_file(folder/"image_hashes.jsonl"),
                reuse_quality=geometry in ("resize_only","pinned_aligned"),
                stage_code_sha256=sha256_file(Path(__file__)),
                face_geometry_sha256=None if obj is None else sha256_file(Path(obj.__file__)))
    if receipt.is_file():
        saved = read_json(receipt)
        if saved["contract"]!=plan:
            raise ValueError("Prepared pixel contract changed")
        require_equal(pixels_path,saved["pixel_sha256"])
        require_equal(quality_path,saved["quality_sha256"])
        return pixels_path,quality_path,saved
    n = len(pop)
    disk = shutil.disk_usage(output)
    if disk.free < n*112*112*3+(2<<30):
        raise OSError("Insufficient space for the official evaluation scratch")
    quality_model,pfld = None,None
    if not plan["reuse_quality"]:
        quality_input = report["contract"]["inputs"]["identity"]
        spec = quality_input["quality"]
        require_equal(Path(spec["checkpoint"]),quality_input["quality_checkpoint_sha256"])
        quality_model,_ = load_cr_fiqa(spec["checkpoint"],variant=spec["variant"],device="cuda")
    if geometry=="pfld_5pt_fallback":
        pfld = obj.pfld_model()
    pixels = np.lib.format.open_memmap(pixels_path,mode="w+",dtype=np.uint8,shape=(n,112,112,3))
    quality = np.empty(n,dtype=np.float32)
    if plan["reuse_quality"]:
        quality[:] = np.load(folder/"quality.npy",allow_pickle=False)
    counts = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0,n,batch):
            stop = min(start+batch,n)
            checked = list(pool.map(read_pixels,pop.image_path.iloc[start:stop],
                                    [x["sha256"] for x in ledger[start:stop]]))
            if pfld is not None:
                transformed = obj.align_batch(pfld,checked)
                for img,(_,reason) in zip(checked,transformed,strict=True):
                    counts[obj.size_bin(img)][reason] += 1
                    counts["all"][reason] += 1
                result = np.stack([row[0] for row in transformed])
            elif geometry=="aspect_pad":
                result = np.stack([obj.aspect_pad(img) for img in checked])
            else:
                if geometry=="pinned_aligned" and any(img.shape!=(112,112,3) for img in checked):
                    raise ValueError("Aligned transfer manifest does not contain 112×112 crops")
                result = np.stack([cv2.resize(img,(112,112),interpolation=cv2.INTER_CUBIC)
                                   if img.shape!=(112,112,3) else img for img in checked])
            pixels[start:stop] = result
            if quality_model is not None:
                quality[start:stop] = infer_cr_fiqa_scores(quality_model,result[...,::-1].copy(),
                                                          batch_size=16,device="cuda")
            if (start//batch)%256==0:
                print(f"official pixels {dataset}/{geometry}: {stop}/{n}",flush=True)
    pixels.flush()
    pixels._mmap.close()
    np.save(quality_path,quality)
    if not np.isfinite(quality).all():
        raise ValueError("Quality cache contains non-finite results")
    stats = {}
    for key,count in counts.items():
        total = sum(count.values())
        stats[key] = dict(images=total,aligned=count["aligned"],fallback=total-count["aligned"],
                          align_rate=count["aligned"]/total,fallback_rate=1-count["aligned"]/total,
                          reasons=dict(count))
    saved = dict(contract=plan,images=n,pixel_sha256=sha256_file(pixels_path),quality_sha256=sha256_file(quality_path),
                 geometry_audit=stats)
    write_json(receipt,saved)
    return pixels_path,quality_path,saved


@torch.inference_mode()
def infer(backbone,pixels,batch=128):
    output = np.empty((len(pixels),1024),np.float32)
    for start in range(0,len(pixels),batch):
        data = np.array(pixels[start:start+batch],copy=True)
        x = torch.from_numpy(data).cuda().permute(0,3,1,2).float()
        y = backbone((x-127.5)/128.)
        y = torch.nn.functional.normalize(y,dim=1)
        output[start:start+len(data)] = y.cpu().numpy()
    if not (np.isfinite(output).all() and np.allclose(np.linalg.norm(output,axis=1),1,atol=2e-5)):
        raise ValueError("Invalid CUDA output")
    return output


def load_new_backbone(model):
    weight = Path(model["path"])/"backbone.pt"
    require_equal(weight,model["weights_sha256"])
    net = FaceXMobileFaceNet(1024)
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True),strict=True)
    return net.cuda().float().eval()


def baseline_arcface(net,model,pixels,pop):
    directory = Path(model["checkpoint_directory"])
    output = []
    selected = ~pop.role.eq("pq_development").to_numpy()
    population = pop.loc[selected].reset_index(drop=True)
    # Reuse decoded official pixels; no development or model selection occurs here.
    data = pixels[selected]
    for epoch in (1,3,4,5,10):
        r = model["checkpoint_receipts"][str(epoch)]
        file = directory/r["file"]
        require_equal(file,r["sha256"])
        loaded = torch.load(file,map_location="cpu",weights_only=False)
        if loaded["epoch"]!=epoch or loaded["plan_sha256"]!=model["training_plan_sha256"]:
            raise ValueError("Early ArcFace checkpoint lineage mismatch")
        sd = {k.removeprefix("backbone."):v for k,v in loaded["model"].items() if k.startswith("backbone.")}
        net.load_state_dict(sd,strict=True)
        vec = infer(net,data)
        _,ev = direction_for(population,vec)
        ev["test_unknown_mean_length"] = float(np.linalg.norm(vec[
            population.role.eq("test_unknown_probe")].mean(axis=0,dtype=np.float64)))
        output.append(dict(epoch=epoch,**ev))
        print(f"ArcFace clean_v3 early official diagnostic: epoch {epoch}",flush=True)
    return output


def official_roc(tst,cond,unknown_vectors):
    rows = []
    unknown = tst.loc[~tst.is_mated,"score"].to_numpy()
    _, lengths = estimate_direction(unknown_vectors,unknown)
    diagnostics = dict(rank1=int(tst.true_identity_rank.eq(1).sum()),
                       top20=int(tst.top_k_correct.sum()),unknown_ge_095=int((unknown>=.95).sum()),
                       unknown_all_length=lengths["fit_all_length"],unknown_top10_length=lengths["fit_top_length"])
    for t in TARGETS:
        point = origin_point(tst,cut(tst.score,tst.is_mated,t))
        rows.append(dict(**cond,target=t,formal_fpir_guarantee=False,**point,**diagnostics))
    return rows


def write_raw(rows,folder,name):
    if rows:
        folder.mkdir(parents=True,exist_ok=True)
        pd.concat(rows,ignore_index=True).to_csv(folder/name,index=False)


def evaluate_model(report, model, plan_cache, population_sources, scratch, keep):
    model_arm,head = model["arm"],model["head"]
    folder = scratch/"evaluation"/model_arm/head
    folder.mkdir(parents=True,exist_ok=True)
    completed = folder/"receipt.json"
    if completed.is_file():
        receipt = read_json(completed)
        if receipt["weights_sha256"]!=model["weights_sha256"] or receipt["keep_raw_results"]!=keep:
            raise ValueError("Resumed metrics refer to another checkpoint")
        for name,digest in receipt["files"].items():
            require_equal(folder/name,digest)
        return receipt
    started = time.perf_counter()
    condition = dict(model_arm=model_arm,fit_epoch=model["epoch"],model_head=head)
    net = load_new_backbone(model)
    data = {}
    costs,geometry_audit = [],{}
    for dataset,(pop,ref,ledger,_) in population_sources.items():
        geometry = model["config"][0] if dataset=="survface" else "pinned_aligned"
        key = dataset,geometry
        if key not in plan_cache:
            plan_cache[key] = prepare_pixels(dataset,geometry,pop,ref,ledger,scratch,report)
        pixels,quality,meta = plan_cache[key]
        x = np.load(pixels,mmap_mode="r",allow_pickle=False)
        print(f"embed {model_arm}/{head}/{dataset}: {len(x)} images",flush=True)
        tic = time.perf_counter()
        vectors = infer(net,x)
        costs.append(dict(**condition,dataset=dataset,images=len(x),embedding_seconds=time.perf_counter()-tic,
                          batch_size=128,device=torch.cuda.get_device_name(0)))
        geometry_audit[dataset] = meta
        data[dataset] = (pop,vectors,np.load(quality,allow_pickle=False))
        if keep:
            raw = folder/"raw"
            raw.mkdir(exist_ok=True)
            np.save(raw/f"{dataset}_embeddings.npy",vectors)
    arcface_early = []
    sv,x,q = data["survface"]
    if model_arm==REFERENCE_ARM and head=="arcface":
        source = plan_cache["survface",model["config"][0]][0]
        arcface_early = baseline_arcface(net,model,np.load(source,mmap_mode="r"),sv)
    del net
    u,gate = direction_for(sv,x)
    gate["test_unknown_mean_length"] = float(np.linalg.norm(
        x[sv.role.eq("test_unknown_probe")].mean(axis=0,dtype=np.float64)))
    compression = report["contract"]["config"]["compression"]["survface"]
    training = sv.role.eq("pq_development").to_numpy()
    stage,iso,roc,resources = [],[],[],[]
    for active in sorted({False,gate["gate_applies"]}):
        names = [arm for arm in REPRESENTATIONS if (arm==REPRESENTATIONS[1] and gate["gate_applies"])==active]
        arrays = ({key:(frame,project(z,u),quality) for key,(frame,z,quality) in data.items()}
                  if active else data)
        tic = time.perf_counter()
        codecs = fit_codecs(arrays["survface"][1][training],compression,folder/"codecs"/str(active),
                            seed=SEED,min_points=report["contract"]["config"]["pq_min_points_per_centroid"])
        elapsed = time.perf_counter()-tic
        for profile,(_,_,metadata) in codecs.items():
            resources.append(dict(**condition,**metadata,transformed=active,fit_seconds=elapsed,
                                  direction_payload_bytes=4096 if active else 0))
        pop,z,quality = arrays["survface"]
        scored = {p:survface_frames(pop,z,quality,f,c) for p,(f,c,_) in codecs.items()}
        for arm in names:
            raw = [] if keep else None
            s,i = survface_rows(scored,pop,head,arm,active,raw=raw)
            stage.extend({**row,**condition} for row in s)
            iso.extend({**row,**condition} for row in i)
            roc.extend(official_roc(scored[ORIGIN][1],dict(**condition,representation=arm,transformed=active),
                                    z[pop.role.eq("test_unknown_probe")]))
            write_raw(raw,folder/"raw",f"survface_{arm}.csv")
        for dataset in ("lfw","rfw"):
            pop,z,quality = arrays[dataset]
            pairs = population_sources[dataset][3]
            raw = [] if keep else None
            s,i = pair_rows(report,head,dataset,active,z,pop,quality,codecs,pairs,raw=raw)
            for arm in names:
                stage.extend({**row,**condition,"arm":arm} for row in s)
                iso.extend({**row,**condition,"arm":arm} for row in i)
            write_raw(raw,folder/"raw",f"{dataset}_{'projected' if active else 'raw'}.csv")
    tables = dict(operating=stage,iso=iso,roc=roc,codec_cost=resources,gpu_cost=costs)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(folder/f"{name}.csv",index=False,float_format="%.17g")
    files = {f.name:sha256_file(f) for f in folder.glob("*.csv")}
    if keep:
        files.update({f.relative_to(folder).as_posix():sha256_file(f)
                      for f in (folder/"raw").glob("*") if f.is_file()})
    receipt = dict(**condition,weights_sha256=model["weights_sha256"],keep_raw_results=keep,
                   gate=gate,arcface_early=arcface_early,geometry_audit=geometry_audit,files=files,
                   seconds=time.perf_counter()-started)
    write_json(completed,receipt)
    return receipt


def check_rows(op,iso,models):
    keys = ["model_arm","head","dataset","group","fold","arm","profile","stage","target"]
    expected = models*51*len(REPRESENTATIONS)*len(PROFILES)*len(STAGES)*len(TARGETS)
    if len(op)!=expected or op.duplicated(keys).any() or iso.duplicated(keys).any():
        raise ValueError("Full evaluation grid incomplete or duplicated")
    applicable = ~(op.stage.eq("0-A")&op.profile.str.startswith("pq_"))
    keep = op.loc[applicable]
    if not np.array_equal(applicable,op.applicable) or set(map(tuple,keep[keys].to_numpy()))!=set(map(tuple,iso[keys].to_numpy())):
        raise ValueError("Applicability and matched-FP coverage disagree")
    if (not np.allclose(keep.tp_rate,keep.tp/keep.registered)
            or not np.allclose(keep.fp_rate,keep.fp/keep.non_mated)
            or (keep.target_met!=(keep.fp/keep.non_mated<=keep.target)).any()
            or (keep.tp+keep.rank_fail+keep.threshold_fail!=keep.registered).any()):
        raise ValueError("Operating count and denominator invariant failed")
    fold = op.dataset.ne("survface")
    if (not ((op.loc[fold,"registered"]==300)&(op.loc[fold,"non_mated"]==300)).all()
            or not ((op.loc[~fold,"registered"]==60423)&(op.loc[~fold,"non_mated"]==121736)).all()):
        raise ValueError("Test cohort shape differs from the pinned protocol")
    if iso.groupby([k for k in keys if k!="stage"]).matched_fp.nunique().ne(1).any():
        raise ValueError("Iso-FP stages used different false accept counts")


def comparisons(op,iso):
    cols = ["dataset","group","fold","head","arm","profile","stage","target"]
    old_sv = pd.read_csv(OLD_STUDY/"partA_survface_summary.csv",float_precision="round_trip")
    old_transfer = pd.concat([pd.read_csv(f,float_precision="round_trip")
                              for f in OLD_STUDY.glob("partA_transfer_*.csv")
                              if "_rollup_" not in f.name],ignore_index=True)
    old = pd.concat([old_sv,old_transfer],ignore_index=True)
    old = old[old.arm.isin(REPRESENTATIONS)]
    if old.duplicated(cols).any() or len(old)!=4*51*2*5*5*4:
        raise ValueError("Prior warmed-study contrast grid differs")
    old = old[cols+["tp","fp","tp_rate","fp_rate","target_met"]]
    compare = op.merge(old,on=cols,how="left",suffixes=("","_old"),validate="many_to_one",indicator=True)
    if compare["_merge"].ne("both").any():
        raise ValueError("New and old protocol or profile differ")
    compare = compare.drop(columns="_merge")
    for column in ("tp_rate","fp_rate"):
        compare[f"delta_{column}_pp"] = 100*(compare[column]-compare[f"{column}_old"])
    keys = [*cols[:-2],"target","model_arm"]
    quality = iso[iso.stage.isin(["continuous_fiqa","continuous_const"])].pivot(
        index=keys,columns="stage",values=["tp","matched_fp","tp_rate"]).reset_index()
    quality.columns = ["_".join(str(i) for i in c if i) for c in quality.columns]
    if (quality.matched_fp_continuous_const!=quality.matched_fp_continuous_fiqa).any():
        raise ValueError("FBCC comparison has unmatched false positives")
    quality["fiqa_delta_tpir_pp"] = 100*(quality.tp_rate_continuous_fiqa-quality.tp_rate_continuous_const)
    core = op[cols+["model_arm","tp_rate","fp_rate","tp","fp","target_met"]].copy()
    c0 = core[core.model_arm.eq(REFERENCE_ARM)].drop(columns="model_arm")
    within = core.merge(c0,on=cols,how="left",suffixes=("","_c0"),validate="many_to_one",indicator=True)
    if within["_merge"].ne("both").any():
        raise ValueError("Missing corresponding new C0 comparison")
    within = within.drop(columns="_merge")
    for name in ("tp_rate","fp_rate"):
        within[f"delta_{name}_pp"] = 100*(within[name]-within[f"{name}_c0"])
    return compare,quality,within


def original_main_reference(report,op):
    """Retain the original full744 operating metrics beside the phase-1 split baseline."""
    frames = []
    for head,dataset in itertools.product(HEADS,DATASETS):
        path = f"survface_{head}_resize_only_s8972_{dataset}_metrics.csv"
        require_equal(SOURCE/path,report["files"][path])
        data = pd.read_csv(SOURCE/path,float_precision="round_trip")
        if dataset=="survface":
            data = data.rename(columns={"target_fpir":"target","tpir":"tp_rate","realized_fpir":"fp_rate",
                                        "true_positive_count":"tp","false_positive_count":"fp"})
            data = data.assign(group="all",fold=0)
        else:
            data = data.rename(columns={"target_fmr":"target","tar":"tp_rate","realized_fmr":"fp_rate",
                                        "true_accepts":"tp","false_accepts":"fp"})
        data = data.rename(columns={"compression_profile":"profile","method":"stage",
                                    "target_met_on_test":"target_met"})
        frames.append(data.assign(head=head,dataset=dataset))
    keys = ["dataset","group","fold","head","profile","stage","target"]
    metrics = ["tp","fp","tp_rate","fp_rate","target_met"]
    prior = pd.concat(frames,ignore_index=True)[keys+metrics]
    current = op[op.stage.isin(("global_safe","continuous_const","continuous_fiqa"))]
    answer = current.merge(prior,on=keys,how="left",suffixes=("","_official_full744"),
                           validate="many_to_one",indicator=True)
    if answer["_merge"].ne("both").any():
        raise ValueError("Original completed report is missing a comparison row")
    return answer.drop(columns="_merge")


def origin_direction_reference(new):
    old = pd.read_csv(OLD_STUDY/"partB_epoch_trajectory.csv",float_precision="round_trip")
    old = old.query("epoch==40 and policy=='roc' and dataset=='survface' and variant=='raw'")
    columns = ["target","rank1","top20","unknown_ge_095","unknown_all_length","unknown_top10_length","tpir","realized_fpir"]
    original = new[new.representation.eq(REPRESENTATIONS[0])]
    result = original.merge(old[["head",*columns]].rename(columns={"head":"model_head"}),
                            how="left",on=["model_head","target"],suffixes=("","_old"),validate="many_to_one",
                            indicator=True)
    if result["_merge"].ne("both").any():
        raise ValueError("Missing prior raw Origin direction statistics")
    return result.drop(columns="_merge")


def checked_geometry(summary, expected_images):
    """Check the original long-side bins and the overall PFLD success/fallback rates."""
    bins = ("<16", "16–23", "24–31", ">=32")
    if set(summary) != {"all", *bins} or summary["all"]["images"] != expected_images:
        raise ValueError("Incomplete PFLD coverage")
    for key in ("images", "aligned", "fallback"):
        if sum(summary[b][key] for b in bins) != summary["all"][key]:
            raise ValueError("Inconsistent PFLD resolution totals")
    for row in summary.values():
        n = row["images"]
        if (n <= 0 or row["aligned"] + row["fallback"] != n
                or sum(row["reasons"].values()) != n or row["reasons"].get("aligned",0) != row["aligned"]
                or not np.isclose(row["align_rate"], row["aligned"]/n, rtol=0, atol=1e-15)
                or not np.isclose(row["fallback_rate"], row["fallback"]/n, rtol=0, atol=1e-15)):
            raise ValueError("Inconsistent PFLD counts or rates")
    return summary


def run(keep):
    if not torch.cuda.is_available():
        raise RuntimeError("New SurvFace evaluation requires CUDA")
    report = pinned_report()
    old = verify_completed(OLD_STUDY)
    models,decision = sealed_inventory()
    audit = read_json(TRAINING_ROOT/"development_byte_audit.json")
    tests_path = TRAINING_ROOT/"test_receipts.json"
    refreshed = TRAINING_ROOT/"test_receipts_v3.json"
    if refreshed.is_file():
        tests_path = refreshed
    test_receipts = read_json(tests_path)
    for path,digest in test_receipts.get("checked_sources",{}).items():
        require_equal(Path(path),digest)
    if any(row["exit_code"]!=0 for row in test_receipts["commands"]):
        raise ValueError("A required test command failed")
    for row in test_receipts["commands"]:
        require_equal(TRAINING_ROOT/row["log"],row["sha256"])
    dev_plan = read_json(TRAINING_ROOT/"development_plan.json")
    dev = TRAINING_ROOT/"development_results"
    geometry = {
        key: checked_geometry(read_json(dev/f"{key}_geometry.json")["summary"], dev_plan[count])
        for key,count in (("stage1_train","train_images"),("stage1_dev","development_images"))
    }
    if any(m["config"][0]=="pfld_5pt_fallback" for m in models):
        geometry["stage2_train"] = checked_geometry(
            read_json(TRAINING_ROOT/"geometry/stage2_train_geometry.json")["summary"],176205)
    if (audit["status"]!="passed" or audit["cohort_sha256"]!=dev_plan["cohort"]["cohort_sha256"]
            or any(audit["cross_role_duplicate_bytes"].values())):
        raise ValueError("Development identity and byte audit is missing or mismatched")
    restarts = {f"{receipt.parent.name}.json":receipt
                for receipt in sorted(TRAINING_ROOT.glob("recovery-*/resume.json")) if receipt.is_file()}
    full_restarts = {f"{receipt.parent.name}.json":receipt
                     for receipt in sorted(TRAINING_ROOT.glob("full-recovery-*/resume.json")) if receipt.is_file()}
    provenance = dict(
        report_run=SOURCE.name,report_manifest_sha256=sha256_file(SOURCE/"run_manifest.json"),
        phase1_run=old["run_uid"],phase1_manifest_sha256=sha256_file(OLD_STUDY/"manifest.json"),
        new_training_inventory_sha256=sha256_file(TRAINING_ROOT/"inventory.json"),
        development_manifest_sha256=sha256_file(dev/"manifest.json"),
        B2_pfld_5pt_fallback=dict(criteria=dev_plan["geometry"],statistics="pfld_by_long_side_px"),
        B3_lowres_degradation_aug=dict(purpose="Domain gap mitigation control",training_only=True,
                                      ucface_table_i_reproduction=False,settings=dev_plan["degradation"]),
        development_byte_audit_sha256=sha256_file(TRAINING_ROOT/"development_byte_audit.json"),
        test_receipts_sha256=sha256_file(tests_path),
        development_restarts={name:sha256_file(receipt) for name,receipt in restarts.items()},
        full_training_restarts={name:sha256_file(receipt) for name,receipt in full_restarts.items()},
        source_fingerprints=report["contract"]["science"],keep_raw_results=keep,
        modules={f.name:sha256_file(f) for f in Path(__file__).parent.glob("facex_clean_v3_*.py")},
        face_x_modules={f.name:sha256_file(f) for f in (FACEX_SOURCE/"modules").glob("survface_clean_v3_*.py")},
        runtime=dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda,
                     opencv=cv2.__version__,faiss=faiss.__version__,numpy=np.__version__),
        positive_fr_exposure="Official calibration gallery/registered identities were used in full 4255-ID FR; non-mated direction, fit, safety identities were not.",
        device_transfer_policy="CUDA float32 eval; CPU Faiss exact/ADC and post-hoc calibration")
    uid = "clean-v3-"+canonical_sha256(provenance)[:20]
    destination = OUTPUT_ROOT/uid
    scratch = OUTPUT_ROOT/("."+uid+".partial")
    OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
    if destination.is_dir():
        verify_completed(destination)
        return destination
    scratch.mkdir(exist_ok=True)
    with artifact_lock(destination):
        population_sources = official_inputs(report)
        cache = {}
        rows = {}
        evidence = []
        for m in models:
            receipt = evaluate_model(report,m,cache,population_sources,scratch,keep)
            evidence.append(receipt)
            folder = scratch/"evaluation"/m["arm"]/m["head"]
            for name in receipt["files"]:
                if "/" not in name:
                    rows.setdefault(name[:-4],[]).append(pd.read_csv(folder/name,float_precision="round_trip"))
        data = {name:pd.concat(tables,ignore_index=True) for name,tables in rows.items()}
        check_rows(data["operating"],data["iso"],len(models))
        compare, fiqa, within = comparisons(data["operating"],data["iso"])
        original_main = original_main_reference(report,data["operating"])
        publish = mkdtemp(prefix="."+uid+".publish-",dir=OUTPUT_ROOT)
        work = Path(publish)
        tables = dict(
            survface_operating=data["operating"].query("dataset=='survface'"),
            survface_iso_fp=data["iso"].query("dataset=='survface'"),
            survface_origin_roc=data["roc"],codec_cost=data["codec_cost"],gpu_cost=data["gpu_cost"],
            survface_vs_prior=compare.query("dataset=='survface'"),
            survface_vs_new_c0=within.query("dataset=='survface'"),
            survface_vs_original_full744=original_main.query("dataset=='survface'"),
            origin_direction_vs_prior=origin_direction_reference(data["roc"]),
            survface_fbcc_vs_const_iso_fp=fiqa.query("dataset=='survface'"),
            transfer_origin_summary=pd.concat([
                pair_rollup(f).assign(model_arm=arm) for arm,f in data["operating"].query(
                "dataset!='survface' and profile=='origin_1024'").groupby("model_arm")]),
        )
        group_columns=["dataset","group","model_arm","head","profile"]
        for keys,group in data["operating"].query("dataset!='survface'").groupby(group_columns):
            stem = "_".join(keys)
            tables[f"transfer_{stem}"] = group
        for keys,group in data["iso"].query("dataset!='survface'").groupby(group_columns):
            stem = "_".join(keys)
            tables[f"transfer_iso_{stem}"] = group
        for keys,group in original_main.query("dataset!='survface'").groupby(group_columns):
            stem = "_".join(keys)
            columns = ["dataset","group","fold","model_arm","head","arm","profile","stage","target",
                       "tp","fp","tp_rate","fp_rate","target_met","tp_official_full744","fp_official_full744",
                       "tp_rate_official_full744","fp_rate_official_full744","target_met_official_full744"]
            tables[f"transfer_original_ref_{stem}"] = group[columns]
        for (dataset,group,arm),part in compare.query("dataset!='survface'").groupby(
                ["dataset","group","model_arm"]):
            rollups = pair_rollup(part)
            reference = pair_rollup(part.assign(tp=part.tp_old,fp=part.fp_old,fp_rate=part.fp_rate_old))
            keys = ["dataset","group","head","arm","profile","score_space","target","stage","applicable"]
            old_columns = ["tp","fp","tp_rate","fp_rate","target_met","exceeded_folds","max_fold_fmr"]
            reference = reference[keys+old_columns]
            rollups = rollups.merge(reference,on=keys,how="left",suffixes=("","_phase1"),validate="one_to_one")
            rollups["model_arm"] = arm
            tables[f"transfer_summary_{dataset}_{group}_{arm}"] = rollups
        for name,frame in tables.items():
            path = work/f"{name}.csv"
            frame.to_csv(path,index=False,float_format="%.17g")
            if len(pd.read_csv(path))!=len(frame):
                raise ValueError(f"Summary verification failed: {path}")
        write_json(work/"lineage_and_direction.json",dict(decision=decision,evaluation=evidence))
        shutil.copyfile(TRAINING_ROOT/"development_byte_audit.json",work/"development_byte_audit.json")
        shutil.copyfile(tests_path,work/"test_receipts.json")
        for row in test_receipts["commands"]:
            shutil.copyfile(TRAINING_ROOT/row["log"],work/row["log"])
        for key,receipts in (("development_restarts",restarts),("full_training_restarts",full_restarts)):
            for name,receipt in receipts.items():
                destination_receipt = work/name
                shutil.copyfile(receipt,destination_receipt)
                require_equal(destination_receipt,provenance[key][name])
        for name in ("development_plan.json","promotion_plan.json","full_training_plan.json"):
            shutil.copyfile(TRAINING_ROOT/name,work/name)
        shutil.copyfile(dev/"manifest.json",work/"development_manifest.json")
        shutil.copyfile(dev/"HOW_TO_READ.md",work/"development_HOW_TO_READ.md")
        for name in ("development_trajectory.csv","development_training.csv","promotion_gate.csv",
                     "promotion_decision.json","stage1_train_geometry.json","stage1_dev_geometry.json"):
            shutil.copyfile(dev/name,work/name)
        if "stage2_train" in geometry:
            shutil.copyfile(TRAINING_ROOT/"geometry/stage2_train_geometry.json",work/"stage2_train_geometry.json")
            official = [r["geometry_audit"]["survface"] for r in evidence
                        if r["geometry_audit"]["survface"]["contract"]["geometry"]=="pfld_5pt_fallback"]
            if not official or any(r!=official[0] for r in official):
                raise ValueError("Inconsistent official PFLD inputs across models")
            geometry["stage3_survface"] = checked_geometry(official[0]["geometry_audit"],official[0]["images"])
        if keep:
            for model in models:
                for name in ("raw","codecs"):
                    src = scratch/"evaluation"/model["arm"]/model["head"]/name
                    if src.is_dir():
                        shutil.copytree(src,work/"raw"/model["arm"]/model["head"]/name)
        guide = Path(__file__).with_name("facex_clean_v3_transfer_GUIDE.md")
        shutil.copyfile(guide,work/"HOW_TO_READ.md")
        inventory = {}
        for f in work.rglob("*"):
            if f.is_file():
                n = f.stat().st_size
                key = f.relative_to(work).as_posix()
                inventory[key] = dict(sha256=sha256_file(f),bytes=n,
                                      estimated_text_tokens=None if key.startswith("raw/") else (n+2)//3)
        priority = ["HOW_TO_READ.md","promotion_decision.json","promotion_gate.csv","survface_operating.csv",
                    "survface_origin_roc.csv","origin_direction_vs_prior.csv","survface_vs_prior.csv","survface_fbcc_vs_const_iso_fp.csv",
                    "transfer_origin_summary.csv","lineage_and_direction.json"]
        write_json(work/"manifest.json",dict(status="completed",run_uid=uid,contract=provenance,files=inventory,
                    pfld_by_long_side_px=geometry,
                    counts={k:len(v) for k,v in data.items()},keep_raw_results=keep,
                    recommended_upload_order=priority+sorted(k for k in inventory if k not in priority and
                                                             not k.startswith("raw/"))))
        (work/"COMPLETED").write_text(sha256_file(work/"manifest.json")+"\n",encoding="utf-8")
        os.rename(work,destination)
        verify_completed(destination)
        if not keep and scratch.resolve().parent==OUTPUT_ROOT.resolve() and scratch.name=="."+uid+".partial":
            shutil.rmtree(scratch)
    return destination


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-raw-results",action="store_true",default=KEEP_RAW_RESULTS)
    args=parser.parse_args()
    faiss.omp_set_num_threads(4)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    with threadpool_limits(4):
        print(run(args.keep_raw_results))


if __name__=="__main__":
    main()
