"""Frozen gallery-only product quantization and paired comparisons; no fitting or dataset I/O."""
from __future__ import annotations
import math
import numpy as np
from .contract import need, digest

K = (1,5,10,20)
METRICS = ("Rank1","Rank5","Rank10","Rank20","mAP")


def as_units(raw):
    need(raw.dtype==np.float32 and raw.ndim==2 and raw.shape[1]==512,"input descriptor")
    norms=np.linalg.norm(raw,axis=1,keepdims=True)
    need(np.isfinite(norms).all() and (norms>1.e-12).all(),"raw norm")
    units=np.ascontiguousarray(raw/norms,dtype=np.float32)
    need(np.isfinite(units).all() and np.abs(np.linalg.norm(units,axis=1)-1).max()<1.e-6,"unit vector")
    return units


def pq64(gallery,centroids):
    """Assign to saved 64x256x8 FP32 centers using the original Faiss CPU encoder."""
    import faiss
    need(gallery.dtype==centroids.dtype==np.float32 and gallery.ndim==2 and gallery.shape[1]==512
         and len(gallery)>0 and centroids.shape==(64,256,8),"PQ64 dimensions")
    need(np.isfinite(centroids).all() and np.max(np.abs(np.linalg.norm(gallery,axis=1)-1))<1.e-6,"invalid codec input")
    faiss.omp_set_num_threads(1)
    pq=faiss.ProductQuantizer(512,64,8)
    flat=np.ascontiguousarray(centroids.reshape(-1))
    key=digest(flat.tobytes())
    faiss.copy_array_to_vector(flat,pq.centroids)
    need(pq.code_size==64 and pq.dsub==8 and pq.ksub==256 and np.array_equal(faiss.vector_to_array(pq.centroids),flat),
         "frozen centroids")
    n=len(gallery)
    codes=np.empty((n,64),dtype=np.uint8)
    out=np.empty((n,512),dtype=np.float32)
    err=0.
    sub=np.arange(64)[None,:]
    for i in range(0,n,4096):
        a=np.ascontiguousarray(gallery[i:i+4096])
        idx=pq.compute_codes(a)
        need(idx.shape==(len(a),64) and idx.dtype==np.uint8,"PQ64 codes")
        z=pq.decode(idx)
        manual=centroids[sub,idx].reshape(-1,512)
        need(z.dtype==np.float32 and np.array_equal(z,manual) and np.any(z!=0,axis=1).all(),"decode validation")
        err+=float(np.square(a.astype(np.float64)-z).sum())
        codes[i:i+len(a)]=idx
        out[i:i+len(a)]=z
    need(digest(faiss.vector_to_array(pq.centroids).tobytes())==key==digest(flat.tobytes()),"codebook modified")
    # Check alignment and nearest-centre property independently in double precision.
    samples=np.unique(np.linspace(0,n-1,min(n,64),dtype=np.int64))
    worst=0.
    for i in samples:
        delta=centroids.astype(np.float64)-gallery[i].reshape(64,1,8)
        d=np.square(delta).sum(axis=2)
        gap=d[np.arange(64),codes[i]]-d.min(axis=1)
        worst=max(worst,float(gap.max()))
    need(worst<=1e-6,"nearest centroid audit")
    return codes,out,dict(m=64,k=256,nbits=8,subdim=8,faiss_version=str(faiss.__version__),
            float32_centers_sha256=key,frozen=True,fit=False,assignment_queries=0,
            assigned_gallery=n,decoded_exact=n,max_nearest_gap=worst,nearest_checks=len(samples)*64,
            mean_squared_euclidean_error=err/n,decoded_norm_mean=float(np.linalg.norm(out,axis=1).mean(dtype=np.float64)),
            codes_sha256=digest(memoryview(codes)),reconstructed_sha256=digest(memoryview(out)))


def recount(positives,ap,gallery_ids,probe_ids,n_gallery):
    """Independent full-query AP via sequential recall increments and previous precision."""
    labels,counts=np.unique(gallery_ids,return_counts=True)
    positives_per=dict(zip(labels.tolist(),counts.tolist(),strict=True))
    need(len(positives)==len(probe_ids)==len(ap) and np.isfinite(ap).all(),"query count")
    worst=0.
    for row,v,label in zip(positives,ap,probe_ids,strict=True):
        need(len(row)==positives_per[int(label)] and len(row)>0 and row[0]>=1 and row[-1]<=n_gallery and
             all(b>a for a,b in zip(row,row[1:])),"positive locations")
        total=0.
        oldrec=0.
        for j,pos in enumerate(row,1):
            prev=(j-1)/(pos-1) if pos>1 else 1.
            rec=j/len(row)
            total+=(rec-oldrec)*(prev+j/pos)*.5
            oldrec=rec
        worst=max(worst,abs(float(v)-total))
    need(worst<=1.e-12,"AP mismatch")
    return worst


def indicators(first,ap):
    need(len(first)==len(ap)>0 and np.all(first>=1) and np.isfinite(ap).all() and ((0<=ap)&(ap<=1)).all(),"query metrics")
    return np.column_stack([first<=k for k in K]+[ap]).astype(np.float64)


def compare(a,b,ids,draws=2000,seed=8972):
    """Fixed gallery, paired cluster bootstrap over query identities, reweight by probe count."""
    need(a.shape==b.shape==(len(ids),5) and draws>=2,"paired rows")
    groups,inverse=np.unique(ids,return_inverse=True)
    den=np.bincount(inverse).astype(np.float64)
    full=np.column_stack((a,b,b-a))
    totals=np.vstack([np.bincount(inverse,weights=v)for v in full.T]).T
    g=len(groups)
    rng=np.random.default_rng(seed)
    boot=np.empty((draws,15),dtype=np.float64)
    for start in range(0,draws,50):
        weights=rng.integers(0,g,size=(min(50,draws-start),g))
        boot[start:start+len(weights)]=totals[weights].sum(axis=1)/den[weights].sum(axis=1,keepdims=True)
    lower,upper=np.quantile(100*boot,[.025,.975],axis=0,method="linear")
    out={}
    for col,key in enumerate(METRICS):
        x,y=a[:,col],b[:,col]
        origin=100*math.fsum(x)/len(ids)
        compressed=100*math.fsum(y)/len(ids)
        delta=100*math.fsum(y-x)/len(ids)
        need(abs(compressed-origin-delta)<1e-11,"delta")
        rec=dict(origin_pct=origin,pq64_pct=compressed,delta_pp=delta,
                 ci_origin_pct=[float(lower[col]),float(upper[col])],
                 ci_pq64_pct=[float(lower[5+col]),float(upper[5+col])],
                 ci_delta_pp=[float(lower[10+col]),float(upper[10+col])],
                 increased=int((y>x).sum()),decreased=int((y<x).sum()),same=int((x==y).sum()))
        if col<4:
            rec.update(origin_hits=int(x.sum()),pq64_hits=int(y.sum()),delta_hits=int(y.sum()-x.sum()),
                       kept_hits=int(((x==1)&(y==1)).sum()),both_miss=int(((x==0)&(y==0)).sum()))
            need(rec["delta_hits"]==rec["increased"]-rec["decreased"] and
                 rec["kept_hits"]+rec["both_miss"]==rec["same"],"paired count conservation")
        out[key]=rec
    return dict(n=int(len(ids)),unique_probe_clusters=g,draws=draws,seed=seed,
                method="paired by original query label, query-weighted, percentile 95%, fixed gallery and codebook",
                metrics=out,replicate_sha256=digest(memoryview(boot)))
