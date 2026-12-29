"""CPU-only A1b. No retrieval of any official query or new fitting of a codec."""
import time
import os
import numpy as np
import torch
import torch.nn.functional as F
from research.btnet_campaign import calibration_pq as legacy
from research.btnet_g3.evaluator import accumulate_gallery_templates
from .contract import (DEV, CODEC, load, save, stage_rows, quality_for_roles, require, now, table)


def load_array(p):
    return np.load(p, allow_pickle=False, mmap_mode="r")


def fetch(fam, role, sub):
    idx = sub["index"]
    a = DEV[fam]
    require(np.array_equal(load_array(a / f"{role}_branch.npy")[idx],sub["branch"]), "branch order")
    v = load_array(a / f"{role}_raw.npy")[idx]
    require(v.shape==(len(idx),512) and v.dtype==np.float32 and np.isfinite(v).all(),"embedding shape")
    if role!="Gd":
        norm = load_array(a / f"{role}_raw_norm.npy")[idx]
        require((norm>0).all() and np.array_equal(norm,np.linalg.norm(v.astype(np.float64),axis=1).astype(np.float32)),
                "query norm drift")
        sub["raw_norm"]=norm.astype(np.float64)
    return torch.from_numpy(v)


def gallery(run, fam):
    rows = load(run / "private/roster_Gd.npz")
    order = load_array(DEV[fam] / "Gd_branch_order.npy")
    require(np.array_equal(order,np.argsort(-rows["branch"],kind="stable")), "Gd branch order")
    v = fetch(fam,"Gd",rows)
    ix = torch.from_numpy(np.array(order,dtype=np.int64))
    lab = torch.from_numpy(rows["identity"].astype(np.int64))
    return accumulate_gallery_templates(v[ix],lab[ix],3000).unit.numpy()


def score_chunk(q, centroids, code_t):
    """Same float32 reduction order as nested_calibration_v2. No CUDA calls."""
    m = len(centroids)
    subs = q.reshape(len(q),m,-1)
    dist = torch.zeros((len(q),code_t.shape[1]),dtype=torch.float32)
    # Keep the LUT working set bounded and sum the subspaces in their original order.
    for start in range(0,m,8):
        stop=min(start+8,m)
        d = subs[:,start:stop,None,:] - centroids[None,start:stop,:,:]
        lut = torch.from_numpy(np.sum(d*d,axis=3,dtype=np.float32))
        for j in range(start,stop):
            dist.add_(lut[:,j-start,:].index_select(1,code_t[j]))
    return -dist.numpy()


def search(q, gallery_unit, labels, codec, block, origin_block):
    """Verify sample blocks against canonical CPU paths and a stable independent sort."""
    n=len(q)
    require(len(gallery_unit)==3000 and q.shape==(n,512) and np.isfinite(q).all(), "search shape")
    known = labels is not None
    if known:
        require(labels.shape==(n,) and np.min(labels)>=0 and np.max(labels)<3000, "label")
    if codec is None:
        ref=legacy.search_origin_a1b(q,gallery_unit,query_labels=labels,chunk_size=origin_block)
        scores=ref["true_scores" if known else "u_max"]
        ranks=ref.get("true_ranks",np.zeros(n,dtype=np.int64))
        step=origin_block
    else:
        cents,codes=codec
        indices=torch.from_numpy(codes.T.copy().astype(np.int64))
        scores=np.empty(n,dtype=np.float32)
        ranks=np.zeros(n,dtype=np.int64)
        step=block
    audited=0
    for i in range(0,n,step):
        sl=slice(i,min(n,i+step))
        marked=i==0 or i+step>=n
        if codec is None:
            if not marked:continue
            z=torch.mm(torch.from_numpy(q[sl]),torch.from_numpy(gallery_unit).T).numpy()
        else:
            z=score_chunk(q[sl],cents,indices)
            require(np.isfinite(z).all(),"ADC finite")
            if known:
                _,scores[sl],ranks[sl]=legacy._rank_block_a1b_np(z,labels[sl])
            else:
                scores[sl]=z.max(axis=1)
        if marked:
            ix=np.arange(min(len(z),32))
            if codec is not None:
                check=legacy._adc_scores_chunk(q[sl][ix],cents,codes)
                require(np.array_equal(z[ix],check),"ADC parity")
            else:
                double=q[sl][ix].astype(np.float64) @ gallery_unit.astype(np.float64).T
                require(np.max(np.abs(z[ix]-double)) < 2e-6,"cosine reference")
            order=np.argsort(-z[ix],axis=1,kind="stable")
            if known:
                lab=labels[sl][ix]
                require(np.array_equal(scores[sl][ix],z[ix,lab]) and
                        np.array_equal(ranks[sl][ix],1+(order==lab[:,None]).argmax(axis=1)),"A1b check")
            else:
                require(np.array_equal(scores[sl][ix], z[ix,order[:,0]]),"top1")
            audited+=len(ix)
    require(np.isfinite(scores).all() and (not known or (ranks.min()>=1 and ranks.max()<=3000)), "rank range")
    return scores,ranks.astype(np.int16),audited


def retrieve(run,cfg,scope):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    torch.set_num_threads(cfg["limits"]["threads"])
    torch.set_num_interop_threads(1)
    rows=stage_rows(run,scope)
    quality_for_roles(rows)
    stats=[]
    for fam in cfg["family"]:
        with torch.no_grad():
            gd=gallery(run,fam)
            require(gd.shape==(3000,512) and np.isfinite(gd).all(),"gallery")
            for role,meta in rows.items():
                sub=dict(meta)
                q=F.normalize(fetch(fam,role,sub),dim=1).numpy()
                require(np.max(np.abs(np.linalg.norm(q,axis=1)-1))<1e-6,"query unit")
                save(run/"private"/f"{scope}_{fam}_{role}_features.npz",**sub)
                labels=sub["identity"] if role=="Kd" else None
                for pf in cfg["profile"]:
                    start=time.monotonic()
                    codec=None
                    if pf!="Origin":
                        m=int(pf[2:])
                        c,g=[np.load(CODEC/fam/f"{pf}_{s}.npy",allow_pickle=False) for s in ("centroids","gd_codes")]
                        require(c.shape==(m,256,512//m) and c.dtype==np.float32 and np.isfinite(c).all()
                                and g.shape==(3000,m) and g.dtype==np.uint8,"PQ source")
                        codec=c,g
                    scores,ranks,n=search(q,gd,labels,codec,cfg["limits"]["adc_block"],cfg["limits"]["origin_block"])
                    path=run/"private"/f"{scope}_{fam}_{role}_{pf}.npz"
                    pin=save(path,score=scores,rank=ranks,index=sub["index"])
                    elapsed=time.monotonic()-start
                    stats.append(dict(scope=scope,family=fam,role=role,profile=pf,queries=len(q),checked=n,
                                      elapsed_s=elapsed,digest=pin))
                    print(now(),scope,len(stats),"/",8*len(rows),fam,role,pf,len(q),round(elapsed,2),"s",flush=True)
    table(run/"checks"/f"{scope}_retrieval.csv",stats)
    return dict(scope=scope,rows={k:len(v["index"]) for k,v in rows.items()},cpu_only=True,
                checks=sum(x["checked"] for x in stats),time_s=sum(x["elapsed_s"] for x in stats),
                torch=torch.__version__,threads=torch.get_num_threads(),torch_cuda_initialized=torch.cuda.is_initialized(),
                roles=list(rows),batch=[cfg["limits"]["origin_block"],cfg["limits"]["adc_block"]])
