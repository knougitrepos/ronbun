"""Pass the frozen G5 gallery and codec through the stage 1 CPU score definitions."""
from __future__ import annotations

import os
import time
import numpy as np

from . import contract as c
from .contract import need,pin,read,table,sha
from .source import save,npz


def distances(new,old):
    need(new.shape==old.shape and new.ndim==2 and new.shape[1]==512 and new.dtype==old.dtype==np.float32,
         "embedding format")
    a=new.astype(np.float64)
    b=old.astype(np.float64)
    an=np.linalg.norm(a,axis=1)
    bn=np.linalg.norm(b,axis=1)
    need(np.isfinite(a).all() and np.isfinite(b).all() and min(an.min(),bn.min())>1e-12,"embedding support")
    return (np.linalg.norm(a-b,axis=1)/bn,np.linalg.norm(a/an[:,None]-b/bn[:,None],axis=1))


def cuts(run):
    data={role:npz(run/"private"/f"index_{role}.npz") for role in c.ROLES}
    n=len(data["Kd"]["vi"])
    return data,{"Kd":slice(0,n),"fit":slice(n,None)}


def raw(run,case):
    rec=read(run/"checks"/(case+".gpu.json"))
    need(rec["status"]=="PASS" and rec["case"]==case,"GPU receipt")
    mat=np.load(pin(run/"private"/(case+".npy"),rec["sha256"]),allow_pickle=False)
    need(mat.shape==(3296,512) and mat.dtype==np.float32 and np.isfinite(mat).all(),"embedding matrix")
    return rec,mat


def compare_native(run,cfg,fam,r):
    tag=f"{fam}{r}"
    proof,x=raw(run,tag)
    info,sl=cuts(run)
    dev=c.STORE/cfg["ground"]["development"][fam]
    refs=read(run/"checks/input_hashes.json")
    tests=[]
    if fam=="Parent":
        other=read(run/"checks"/f"FT{r}.gpu.json")
        need(other["ordered_pixels_hash"]==proof["ordered_pixels_hash"] and other["member"]!=proof["member"]
             and other["sha256"]!=proof["sha256"],"preprocessing or family mismatch")
    for role,sub in info.items():
        mask=sub["native"]==r
        f=dev/(role+"_raw.npy")
        ref=np.load(pin(f,refs[str(f)]),mmap_mode="r",allow_pickle=False)[sub["ro"][mask]]
        obs=x[sl[role]][mask]
        a,b=distances(obs,ref)
        tests.append(dict(case=tag,role=role,n=len(obs),exact_rows=int(np.all(obs.view(np.uint32)==ref.view(np.uint32),axis=1).sum()),
                          raw_max_abs=float(abs(obs-ref).max()),relative_max=float(a.max()),unit_max=float(b.max())))
        need(a.max()<=cfg["gates"]["raw_relative_l2"] and b.max()<=cfg["gates"]["unit_l2"],"G5 native drift")
    need(sum(v["n"] for v in tests)==(2145 if r==14 else 1151),"native row count")
    return tests


def ranked(scores,labels):
    """Rank through two independent definitions, including stable tied blocks."""
    need(scores.ndim==2 and np.isfinite(scores).all(),"bad score matrix")
    n,g=scores.shape
    best=scores.max(axis=1)
    order=np.argsort(-scores,axis=1,kind="stable")
    ix=np.arange(n)
    need(np.array_equal(best,scores[ix,order[:,0]]),"top1 mismatch")
    ranks=np.zeros(n,dtype=np.int16)
    score=best
    if labels is not None:
        need(labels.shape==(n,) and labels.min()>=0 and labels.max()<g,"label range")
        score=scores[ix,labels]
        ranks=1+(scores>score[:,None]).sum(axis=1)+((scores==score[:,None]) &
                  (np.arange(g)[None,:]<labels[:,None])).sum(axis=1)
        need(np.array_equal(ranks,1+np.argmax(order==labels[:,None],axis=1)),"ordinal mismatch")
    return score,ranks.astype(np.int16),best,order[:,0].astype(np.int16)


def get_scores(q,gd,labels,codec,sub,full_size,exp):
    import torch
    from research.btnet_np.scores import score_chunk
    from research.btnet_campaign.calibration_pq import _adc_scores_chunk
    n=len(q)
    need(gd.shape==(3000,512) and q.shape==(n,512) and np.isfinite(q).all()
         and np.max(abs(np.linalg.norm(q,axis=1)-1))<1e-6,"unit vectors")
    result={k:np.empty(n,dt) for k,dt in (("score","<f4"),("rank","<i2"),("maximum","<f4"),("winner","<i2"))}
    filled=np.zeros(n,dtype=np.int8)
    if codec is None:
        # Preserve prior FP32 GEMM shape and row index, even for a short last block.
        chunk=exp["origin_block"]
        blocks=[np.flatnonzero(sub["vi"]//chunk==b) for b in np.unique(sub["vi"]//chunk)]
    else:
        centroids,codes=codec
        table_index=torch.from_numpy(codes.T.copy().astype(np.int64))
        chunk=exp["adc_block"]
        blocks=[np.arange(i,min(i+chunk,n)) for i in range(0,n,chunk)]
    for j,ix in enumerate(blocks):
        if codec is None:
            start=int(sub["vi"][ix[0]]//chunk)*chunk
            tmp=np.zeros((min(chunk,full_size-start),512),dtype=np.float32)
            local=sub["vi"][ix]-start
            tmp[local]=q[ix]
            z=torch.mm(torch.from_numpy(tmp),torch.from_numpy(gd).T).numpy()[local]
            ref=q[ix].astype(np.float64) @ gd.astype(np.float64).T
            need(np.max(abs(ref-z))<2e-6,"cosine vs FP64")
        else:
            z=score_chunk(q[ix],centroids,table_index)
            test=np.unique(np.linspace(0,len(ix)-1,num=min(8,len(ix)),dtype=int))
            ref=_adc_scores_chunk(q[ix[test]],centroids,codes)
            need(np.array_equal(z[test],ref),"ADC implementation mismatch")
        v=ranked(z,labels[ix] if labels is not None else None)
        for key,value in zip(result,v,strict=True):
            result[key][ix]=value
        filled[ix]+=1
    need((filled==1).all(),"missing/duplicate ranking")
    return result


def retrieve(run,cfg):
    import torch
    from research.btnet_np.scores import gallery,CODEC
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not torch.cuda.is_initialized(),"CPU ranker")
    e=cfg["experiment"]
    torch.set_num_threads(e["threads"])
    torch.set_num_interop_threads(1)
    info,sl=cuts(run)
    all_checks=[]
    geometry=[]
    with torch.no_grad():
        for fam in e["family"]:
            gd=gallery(c.PREV,fam)
            need(gd.dtype==np.float32 and np.max(abs(np.linalg.norm(gd,axis=1)-1))<1e-6,"A1b templates")
            gd_key=c.digest(gd.tobytes())
            out={r:raw(run,fam+str(r))[1] for r in (14,28)}
            for role,sub in info.items():
                old=npz(c.PREV/"private"/f"validation_{fam}_{role}_features.npz")
                n=len(sub["vi"])
                labels=sub["identity"] if role=="Kd" else None
                emb=np.stack([out[r][sl[role]] for r in (14,28)])
                norm=np.linalg.norm(emb.astype(np.float64),axis=2)
                unit=[torch.nn.functional.normalize(torch.from_numpy(z),dim=1).numpy() for z in emb]
                u=emb.astype(np.float64)/norm[:,:,None]
                cosine=(u[1]*u[0]).sum(axis=1)
                need(np.max(abs(cosine))<=1+1e-12 and np.max(np.abs(norm))<1e10,"embedding geometry")
                save(run/"private"/f"geometry_{fam}_{role}.npz",norm=norm,cosine=cosine)
                for size in (14,15):
                    mask=sub["side"]==size
                    geometry.append(dict(family=fam,role=role,px=size,n=int(mask.sum()),cos_mean=float(cosine[mask].mean()),
                               cos_median=float(np.median(cosine[mask])),cos_p05=float(np.quantile(cosine[mask],.05)),
                               cos_p95=float(np.quantile(cosine[mask],.95)),norm14_mean=float(norm[0,mask].mean()),
                               norm28_mean=float(norm[1,mask].mean())))
                for pf in e["profile"]:
                    begin=time.monotonic()
                    codec=None
                    if pf!="Origin":
                        m=int(pf[2:])
                        centroids,codes=[np.load(CODEC/fam/f"{pf}_{k}.npy",allow_pickle=False) for k in ("centroids","gd_codes")]
                        need(centroids.shape==(m,256,512//m) and centroids.dtype==np.float32 and np.isfinite(centroids).all()
                             and codes.shape==(3000,m) and codes.dtype==np.uint8,"frozen PQ schema")
                        codec=(centroids,codes)
                    original=npz(c.PREV/"private"/f"validation_{fam}_{role}_{pf}.npz")
                    calc=[get_scores(q,gd,labels,codec,sub,len(old["index"]),e) for q in unit]
                    pack={k:np.stack([x[k] for x in calc]) for k in calc[0]}
                    md=(sub["side"]==15).astype(int),np.arange(n)
                    max_diff=float(abs(pack["score"][md]-original["score"][sub["vi"]]).max())
                    rank_errors=int(np.count_nonzero(pack["rank"][md]!=original["rank"][sub["vi"]]))
                    need(max_diff<=cfg["gates"]["score_abs"] and rank_errors==0,"natural score or rank drift")
                    if labels is None:
                        need(np.array_equal(pack["score"],pack["maximum"]) and not pack["rank"].any(),"FP maximum")
                    else:
                        need(np.all((pack["rank"]>=1)&(pack["rank"]<=3000)),"true rank")
                    save(run/"private"/f"search_{fam}_{role}_{pf}.npz",**pack)
                    all_checks.append(dict(family=fam,profile=pf,role=role,n=n,native_score_max_diff=max_diff,
                                rank_differences=rank_errors,ordered_unit_gallery_sha256=gd_key,seconds=time.monotonic()-begin))
                    print(c.now(),"score",len(all_checks),"/16",fam,role,pf,n,"x2",round(time.monotonic()-begin,2),"s",flush=True)
    need(not torch.cuda.is_initialized() and len(all_checks)==16,"search completion")
    table(run/"summary/retrieval.csv",all_checks)
    table(run/"summary/geometry.csv",geometry)
    return dict(torch=torch.__version__,device="cpu",cuda_initialized=False,blocks=len(all_checks),
                ranked=sum(a["n"] for a in all_checks)*2,native_max_abs=max(r["native_score_max_diff"] for r in all_checks),
                rank_errors=sum(r["rank_differences"] for r in all_checks),new_codebook=False)
