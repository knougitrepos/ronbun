"""Closed-set TinyFace evaluation. Only the audited Python evaluator determines benchmark metrics."""
from __future__ import annotations
import csv
import sys
import os
import time
import math
import shutil
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.spatial.distance import cdist
from . import contract as c
from .contract import need, pin, put, sha, get, log, now, digest
from .runtime import INPUT_HASH
from . import comparison as cmp

STEP=16
WORKERS=4
PARTS=16
DIRECT=32


def core():
    # Check the historical evaluator module before importing it into this process.
    origin=get(pin(c.SYN/"12_final.json",c.RECORDS[c.SYN/"12_final.json"]))
    for p in (c.SCRIPTS/"__init__.py",c.SCRIPTS/"evaluator.py"):
        pin(p,origin["files_without_self"][p.relative_to(c.BASE).as_posix()]["sha256"])
    from research.btnet_tinyface import evaluator
    need(evaluator.RANKS==cmp.K and evaluator.DISTRACTOR==-100,"metric contract")
    return evaluator


def counted_positions(col,good):
    # Stable global ranking from counts, no second use of argsort.
    return tuple(sorted(1+int(np.count_nonzero(col<col[j]))+
                        int(np.count_nonzero(col[:j]==col[j]))for j in good))


def independent_subset(g,q,gi,qi,rows):
    idx=np.unique(np.linspace(0,len(q)-1,min(DIRECT,len(q)),dtype=np.int64))
    distances=cdist(q[idx].astype(np.float64),g.astype(np.float64),metric="euclidean")
    for i,col in zip(idx,distances,strict=True):
        good=np.flatnonzero(gi==qi[i])
        rec=counted_positions(col,good)
        need(rec==tuple(rows[i]),"count-based full gallery rank")
    return len(idx)


def evaluation(g,q,gi,qi,label,workers=WORKERS,parts=PARTS,progress=True):
    """Run nonoverlapping probe ranges; every call sees the identical, full gallery, in fixed row order."""
    ev=core()
    m=len(gi)
    need(len(q)==len(qi) and g.shape[1]==q.shape[1] and len(q)>=2*parts,"image alignment")
    t=time.monotonic()
    stop=np.linspace(0,len(q),parts+1,dtype=np.int64)
    positive=[None]*len(q)
    ap=np.full(len(q),np.nan,dtype=np.float64)
    seen=np.zeros(len(q),dtype=np.uint8)
    counts=np.zeros(len(g),dtype=np.int64)
    ties={k:0 for k in cmp.K}
    def block(i):
        a,b=int(stop[i]),int(stop[i+1])
        result=ev.evaluate_features(ev.Features(g[:m],q[a:b],g[m:],gi,qi[a:b]),block_size=STEP,trace=False)
        return a,b,result
    with ThreadPoolExecutor(max_workers=workers)as pool:
        jobs=[pool.submit(block,i)for i in range(parts)]
        try:
            for fut in as_completed(jobs):
                a,b,result=fut.result()
                need(not seen[a:b].any() and len(result.positives)==b-a,"partition")
                positive[a:b]=result.positives
                ap[a:b]=result.ap
                seen[a:b]+=1
                counts+=result.cmc_counts
                for k in ties:ties[k]+=result.boundary_ties[k]
                need(abs(math.fsum(result.ap)/(b-a)-result.mean_ap)<1e-14,"block mAP")
                completed=int(seen.sum())
                elapsed=time.monotonic()-t
                if progress:
                    log("query_block",condition=label,n=completed,total=len(q),elapsed=round(elapsed,2),
                        eta_s=round((len(q)-completed)*elapsed/completed,2))
        except BaseException:
            for fut in jobs:fut.cancel()
            raise
    need((seen==1).all() and counts[-1]==len(q) and np.all(np.diff(counts)>=0),"CMC")
    first=np.asarray([ps[0] for ps in positive],dtype=np.int64)
    independent=np.bincount(first,minlength=len(g)+1)[1:].cumsum()
    need(np.array_equal(independent,counts),"all CMC ranks")
    err=cmp.recount(positive,ap,gi,qi,len(g))
    values=cmp.indicators(first,ap)
    hits={str(k):int(counts[k-1]) for k in cmp.K}
    need([int(x) for x in values[:,:4].sum(axis=0)]==list(hits.values()),"hit recount")
    checked=independent_subset(g,q,gi,qi,positive)
    stat=dict(name=label,probes=len(q),gallery=len(g),gallery_match=len(gi),distractors=len(g)-len(gi),
              correct=hits,ranks_pct={str(k):100*hits[str(k)]/len(q) for k in cmp.K},mAP_pct=100*math.fsum(ap)/len(q),
              cmc_sha256=digest(counts.astype("<i8").tobytes()),nonempty_cmc_entries=int(np.count_nonzero(counts)),
              sum_ap=math.fsum(ap),boundary_ties={str(k):int(v)for k,v in ties.items()},mean_first_rank=float(first.mean()),
              median_first_rank=float(np.median(first)),positive_count=sum(len(r)for r in positive),
              positive_position_hash=c.stream_hash(positive),sequential_ap_max_abs_error=err,full_rank_recounts=checked,
              wall_s=time.monotonic()-t,query_sha256=digest(memoryview(np.ascontiguousarray(q))),
              gallery_sha256=digest(memoryview(np.ascontiguousarray(g))))
    return stat,values,first,positive,counts


def binary_artifact(name,a):
    target=c.PRIVATE/name
    need(target.parent==c.PRIVATE and target.suffix==".npy" and a.flags.c_contiguous,"temporary artifact")
    with target.open("xb")as f:
        np.save(f,a,allow_pickle=False)
    v=np.load(target,mmap_mode="r",allow_pickle=False)
    need(v.dtype==a.dtype and v.shape==a.shape and np.array_equal(a,v),"storage readback")
    del v
    return dict(file=name,bytes=target.stat().st_size,payload_bytes=int(a.nbytes),sha256=sha(target))


def merge(fam,rows,full):
    unit=np.empty((c.N,512),dtype=np.float32)
    seen=np.zeros(c.N,dtype=np.int8)
    for r in c.BRANCHES:
        case=c.cc(fam,r,False)
        proof=get(pin(c.REC/(case+".gpu.json"),full["cases"][case]["receipt"]))
        need(proof["status"]=="PASS" and proof["case"]==case and proof["images"]==c.SIZE[r] and
             not proof["smoke"] and proof["cuda_available"] and proof["family"]==fam,"receipt binding")
        idx=[i for i,row in enumerate(rows)if row[4]==r]
        need(proof["order_hash"]==c.stream_hash(idx),"branch order")
        raw=np.load(pin(c.PRIVATE/(case+".npy"),proof["sha256"]),allow_pickle=False)
        need(raw.shape==(len(idx),512)and raw.dtype==np.float32,"saved descriptors")
        unit[idx]=cmp.as_units(raw)
        seen[idx]+=1
        del raw
    need((seen==1).all(),"missing or repeated image")
    return unit


def verify_order(rows,pre):
    need(len(rows)==c.N and all(r[0].startswith("tinyface/Testing_Set/"+c.roster_role(i)+"/")for i,r in enumerate(rows)),"roles")
    contract=get(c.PRE/"02_evaluator_contract.json")
    expected=contract["roles_from_stage3"]
    for role,subset in (("gallery",rows[:c.M]),("probe",rows[c.G:])):
        need(c.stream_hash((x[0].rsplit("/",1)[-1],x[5])for x in subset)==expected[role]["order_sha256_from_stage3"],"MAT order")
    need(all(r[5]==-100 for r in rows[c.M:c.G])and c.stream_hash(r[0].rsplit("/",1)[-1]for r in rows[c.M:c.G])==
         expected["distractor"]["name_set_sha256_from_stage3"],"distractor order")
    gi=np.array([x[5]for x in rows[:c.M]],dtype=np.int64)
    qi=np.array([x[5]for x in rows[c.G:]],dtype=np.int64)
    need(np.isin(qi,gi).all() and len(np.unique(qi))==2563 and len(np.unique(gi))==2569,"all enrolled")
    return gi,qi

def evaluate_family(fam,rows,full,gi,qi):
    t=time.monotonic()
    desc=merge(fam,rows,full)
    gallery,query=desc[:c.G],desc[c.G:]
    query_hash=digest(memoryview(query))
    log("descriptors_checked",family=fam,count=c.N)
    values={}
    first={}
    output={}
    transient={}
    for profile in ("Origin","PQ64"):
        label=fam+"_"+profile
        before=time.monotonic()
        if profile=="Origin":
            gg=gallery
            file=binary_artifact(label+".npy",gallery)
            size=dict(payload_B=file["payload_bytes"],npy_B=file["bytes"],centroid_B=0,
                      total_payload_B=file["payload_bytes"],total_npy_B=file["bytes"])
            encoding=None
        else:
            p=pin(c.book(fam),c.BOOK[fam])
            book=np.load(p,allow_pickle=False)
            codes,gg,encoding=cmp.pq64(gallery,book)
            file=binary_artifact(label+".npy",codes)
            size=dict(payload_B=file["payload_bytes"],npy_B=file["bytes"],centroid_B=int(book.nbytes),
                      total_payload_B=file["payload_bytes"]+int(book.nbytes),
                      total_npy_B=file["bytes"]+p.stat().st_size,centroid_npy_B=p.stat().st_size)
            need(encoding["assigned_gallery"]==c.G and encoding["assignment_queries"]==0,"gallery only")
            pin(p,c.BOOK[fam])
            del codes
        log("start_metric",name=label,storage=size["total_npy_B"],prep_s=round(time.monotonic()-before,2))
        stats,values[profile],first[profile],pos,counts=evaluation(gg,query,gi,qi,label)
        need(stats["query_sha256"]==query_hash and digest(memoryview(query))==query_hash,"probe drift")
        details=c.PRIVATE/(label+".json")
        put(details,dict(positive_ranks=pos,ap=values[profile][:,4].tolist()))
        transient[label]=[file,dict(file=details.name,bytes=details.stat().st_size,sha256=sha(details))]
        stats.update(storage=size,codec=encoding,condition_wall_s=time.monotonic()-before)
        output[profile]=stats
        put(c.REC/(label+".metrics.json"),stats)
        log("metrics_done",name=label,correct=stats["correct"],mAP=stats["mAP_pct"],seconds=round(stats["condition_wall_s"],3))
        del pos,counts,gg
    comparison=cmp.compare(values["Origin"],values["PQ64"],qi)
    need(comparison["unique_probe_clusters"]==2563 and comparison["n"]==c.Q,"clusters")
    d=first["PQ64"]-first["Origin"]
    ranks=dict(better=int((d<0).sum()),same=int((d==0).sum()),worse=int((d>0).sum()))
    size0=output["Origin"]["storage"];size1=output["PQ64"]["storage"]
    storage={k:dict(ratio=size0[k]/size1[k],reduction_pct=100*(1-size1[k]/size0[k]),saved_B=size0[k]-size1[k])
             for k in ["payload_B","total_payload_B","total_npy_B"]}
    need(size0["total_payload_B"]==c.G*2048 and size1["total_payload_B"]==c.G*64+524288,"storage accounting")
    return dict(outputs=output,paired=comparison,rank_changes=ranks,storage=storage,temporary=transient,
                query_hash=query_hash,book_sha256=c.BOOK[fam],elapsed=time.monotonic()-t)


def run(token):
    t=time.monotonic()
    cfg=c.auth()
    need(c.WIN and sys.flags.dont_write_bytecode and not (c.REC/"evaluation.json").exists(),"exclusive evaluation")
    need(shutil.disk_usage(c.OUT).free>cfg["gates"]["disk_free_gib"]*2**30,"space")
    record=get(pin(c.DOC/"04_evaluation_spec.json",token))
    need(record["id"]==c.ID and record["code"]==c.scripts()and record["threads"]==WORKERS
         and record["parts"]==PARTS and record["step"]==STEP and record["direct"]==DIRECT,"precommit")
    for k in ["OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"]:
        need(os.environ.get(k)=="1","worker policy")
    pre=get(pin(c.REC/"inputs.json",INPUT_HASH))
    for k,v in pre["prior"].items():pin(c.BASE/k,v)
    smoke=get(pin(c.REC/"smoke.json",record["smoke"]))
    full=get(pin(c.REC/"full.json",record["full"]))
    need(all(m["status"]=="PASS"and m["completed"]==8 and m["id"]==c.ID for m in (smoke,full))
         and full["images"]==2*c.N and smoke["images"]==16 and full["smoke_seal"]==record["smoke"],"full validation")
    rows=c.roster(pre)
    gi,qi=verify_order(rows,pre)
    result={}
    for fam in c.FAMS:
        result[fam]=evaluate_family(fam,rows,full,gi,qi)
        put(c.REC/(fam+".paired.json"),result[fam])
    need("torch" not in sys.modules and c.scripts()==record["code"],"CPU-only stage")
    s=dict(id=c.ID,stage="evaluation",status="PASS",time=now(),spec=token,elapsed=time.monotonic()-t,
           complete=4,fit=False,gallery_encoded_only=True,raw_kept=False,matlab="UNVERIFIED",
           reports={fam:sha(c.REC/(fam+".paired.json"))for fam in c.FAMS})
    h=put(c.REC/"evaluation.json",s)
    log("scores_complete",sha256=h,elapsed=s["elapsed"])


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("sealed comparison specification required")
    try:
        run(sys.argv[1])
    except Exception as exc:
        if not (c.OUT/"HOLD.json").exists()and not (c.OUT/"COMPLETED").exists():
            put(c.OUT/"HOLD.json",dict(status="HOLD",time=now(),stage="score",error=type(exc).__name__))
        raise
