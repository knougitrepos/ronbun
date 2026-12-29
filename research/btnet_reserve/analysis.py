"""Development-only arithmetic. All decisions are frozen before looking at the separate matched-count display."""
from __future__ import annotations
import numpy as np
from . import common as c, methods as m
from .common import require

PAIRS=(('reserve','empirical'),('cluster95','empirical'),('reserve','cluster95'))
ORDER=[(name,guard) for name in m.METHODS for guard in m.GUARDS]
def pct(a,b):
    return int(a)*100./int(b) if b else None
def interval(v):
    lo,hi=np.quantile(v,[.025,.975])
    return float(lo),float(hi)
def summary(mask,ids):
    _,inv,tot=np.unique(ids,return_inverse=True,return_counts=True)
    by=np.bincount(inv[mask],minlength=len(tot))
    top=int(np.sort(by)[-5:].sum())
    return dict(event_ids=int(np.sum(by>0)),max_one=int(by.max()),top5=top,
        top5_share_pct=pct(top,mask.sum()),macro_pct=float(100*np.mean(by/tot)))
def routes(q):
    sz=np.rint(np.exp2(q.feats['log2_res'])).astype(int)
    return np.select([sz<=7,sz<=14,sz<=28],[7,14,28],112)
def event_stats(fa,tp,eligible):
    nu,nk=len(fa),len(tp)
    fp=int(fa.sum());hits=int(tp.sum())
    rankfail=int(np.sum(~eligible))
    require(not (tp&~eligible).any(),'outside rank')
    return dict(n_u=nu,fp=fp,fpir_pct=pct(fp,nu),n_k=nk,tp=hits,tpir_pct=pct(hits,nk),
        rank_fail=rankfail,threshold_fail=nk-rankfail-hits)
def mask_signature(bits):
    return c.digest(np.packbits(bits,bitorder='little').tobytes())
def heldout(basic,model,cal,uq,kq):
    fold=basic['fold']
    require(set(uq.fold)==set(kq.fold)=={fold} and fold not in model['source_U']['folds']+cal['source']['folds'],'evaluation boundary')
    ru,rk=(m.residuals(model,q) for q in (uq,kq))
    ub,kb=routes(uq),routes(kq)
    branch=[];full=[];masks=[]
    for meth,guard in ORDER:
        pp=cal['plans'][meth]
        rule=pp['rules'][guard]
        fa=m.decisions(ru[meth],rule)
        tp=kq.eligible & m.decisions(rk[meth],rule)
        if guard=='empirical':
            base_fa,base_tp=fa,tp
        else:
            require(not (fa&~base_fa).any() and not (tp&~base_tp).any(),'a stricter cut added an event')
        data=event_stats(fa,tp,kq.eligible)
        prefix=dict(**basic,method=meth,guard=guard)
        threshold=rule['offset']
        drift=pp['margin']
        full.append(dict(**prefix,train_folds='+'.join(map(str,model['source_U']['folds'])),
            cal_fold=cal['source']['folds'][0],cal_n=cal['source']['n'],cal_budget=cal['budget'],
            cal_limit=rule['limit'],cal_fp=rule['fp'],cal_before=pp['preliminary_fp'],
            cal_tie_underfill=rule['tie_underfill'],cal_floor_underfill=rule['nonnegative_underfill'],
            cal_boundary_size=rule['boundary_multiplicity'],cal_draws_passing=rule['boot_pass'],
            reserve_pp=drift['excess_pp'] if drift and guard=='reserve' else None,
            offset=threshold,reject_all=rule['reject_all'],reason=rule['reason'],
            **data,fp_budget=m.cap(len(uq)),excess_fp=data['fp']-m.cap(len(uq)),met=data['fp']<=m.cap(len(uq)),
            u_equal=int((ru[meth]==threshold).sum()) if threshold is not None else 0,
            k_eligible_equal=int(((rk[meth]==threshold)&kq.eligible).sum()) if threshold is not None else 0,
            **{'u_'+k:v for k,v in summary(fa,uq.identity).items()},u_bit_sha=mask_signature(fa),k_bit_sha=mask_signature(tp)))
        for h in (7,14,28,112):
            here_u=ub==h;here_k=kb==h
            branch.append(dict(**prefix,branch=h,**event_stats(fa[here_u],tp[here_k],kq.eligible[here_k])))
        masks.append((fa,tp))
    return dict(prefix=basic,rows=full,branch=branch,uq=uq,kq=kq,ru=ru,rk=rk,
                fa=np.stack([v[0] for v in masks]),tp=np.stack([v[1] for v in masks]))
def matched(cell):
    # Pure diagnostic from the existing six residuals. Never consulted by the B decision rule.
    q=cell['uq'];k=cell['kq']
    raw=m.cap(len(q))
    arr=[cell['ru'][method] for method in m.METHODS]
    limit,thresholds=m.a.common_boundaries(arr,raw)
    outcome=[]
    for name,tau in zip(m.METHODS,thresholds,strict=True):
        fa=cell['ru'][name]>=tau
        correct=k.eligible & (cell['rk'][name]>=tau)
        require(int(fa.sum())==limit,'shared acceptable FP')
        outcome.append(dict(**cell['prefix'],method=name,nominal_budget=raw,common_fp=limit,
            tie_gap=raw-limit,**event_stats(fa,correct,k.eligible)))
    return outcome
def bootstrap(cells,role,count,seed):
    """Return simultaneous conditional cluster draws across methods, one contribution per held fold."""
    scores=np.zeros((count,len(ORDER)),np.int64)
    totals=np.zeros(count,np.int64)
    seen=set()
    for d in cells:
        which='uq' if role=='fa' else 'kq'
        q=d[which];fold=d['prefix']['fold']
        require(not set(q.identity)&seen,'ID repeated in validation')
        seen.update(q.identity)
        inv,w,den=m.g.draws(q.identity,count,seed+fold)
        by=np.stack([np.bincount(inv[x],minlength=w.shape[1]) for x in d[role]],axis=1).astype(np.int32)
        scores+=w@by
        totals+=den
    return 100.*scores/totals[:,None]
def pool(cells,cfg):
    require([z['prefix']['fold'] for z in cells]==list(range(4)),'missing folds')
    prefix={k:v for k,v in cells[0]['prefix'].items() if k!='fold'}
    require(all(all(item['prefix'][k]==v for k,v in prefix.items()) for item in cells),'cross-arm')
    us=np.concatenate([z['uq'].identity for z in cells]);ks=np.concatenate([z['kq'].identity for z in cells])
    for ids,role in ((us,'fit'),(ks,'Kd')):
        spec=cfg['roles'][role]
        require((len(ids),len(np.unique(ids)))==(spec['n'],spec['ids']),'OOF counts')
    fa=np.concatenate([z['fa'] for z in cells],axis=1)
    tp=np.concatenate([z['tp'] for z in cells],axis=1)
    eligible=np.concatenate([z['kq'].eligible for z in cells])
    boot_u=bootstrap(cells,'fa',cfg['replicates'],cfg['diagnostic_seed_u'])
    boot_k=bootstrap(cells,'tp',cfg['replicates'],cfg['diagnostic_seed_k'])
    out=[];delta=[]
    for j,(method,guard) in enumerate(ORDER):
        chunk=[d['rows'][j] for d in cells]
        ui=interval(boot_u[:,j]);ki=interval(boot_k[:,j])
        rec=event_stats(fa[j],tp[j],eligible)
        out.append(dict(**prefix,method=method,guard=guard,**rec,
            pooled_budget=m.cap(len(us)),sum_fold_budgets=sum(r['fp_budget'] for r in chunk),
            pooled_met=100*rec['fp']<=len(us),folds_met=sum(r['met'] for r in chunk),
            reject_folds=sum(r['reject_all'] for r in chunk),fold_fpir_min_pct=min(r['fpir_pct'] for r in chunk),
            fold_fpir_max_pct=max(r['fpir_pct'] for r in chunk),fpir_low=ui[0],fpir_high=ui[1],
            tpir_low=ki[0],tpir_high=ki[1],**{'u_'+k:v for k,v in summary(fa[j],us).items()},
            k_macro_pct=summary(tp[j],ks)['macro_pct']))
    for method in m.METHODS:
        for g1,g2 in PAIRS:
            i=ORDER.index((method,g1));j=ORDER.index((method,g2))
            di=interval(boot_u[:,i]-boot_u[:,j]);dj=interval(boot_k[:,i]-boot_k[:,j])
            delta.append(dict(**prefix,method=method,first=g1,reference=g2,
                delta_fp=out[i]['fp']-out[j]['fp'],delta_tp=out[i]['tp']-out[j]['tp'],
                delta_fpir_pp=out[i]['fpir_pct']-out[j]['fpir_pct'],delta_tpir_pp=out[i]['tpir_pct']-out[j]['tpir_pct'],
                dfpir_low=di[0],dfpir_high=di[1],dtpir_low=dj[0],dtpir_high=dj[1],
                paired_u_added=int((fa[i]&~fa[j]).sum()),paired_u_removed=int((fa[j]&~fa[i]).sum()),
                paired_k_added=int((tp[i]&~tp[j]).sum()),paired_k_removed=int((tp[j]&~tp[i]).sum()),
                retention_pct=pct(out[i]['tp'],out[j]['tp'])))
    return out,delta
def margin_rows(prefix,model,cal):
    sides=model['directions']
    rec=[]
    for name in m.METHODS:
        mom=cal['plans'][name]['margin']
        a1,b1=(sides if sides else (None,None))
        def v(z):return z['effects'][name]['destination_fp'] if z else None
        rec.append(dict(**prefix,method=name,fit_folds='+'.join(str(x) for x in model['source_U']['folds']),
            forward_fp=v(a1),forward_n=a1['n_u'] if a1 else None,reverse_fp=v(b1),reverse_n=b1['n_u'] if b1 else None,
            excess_pp=mom['excess_pp'] if mom else None,cal_n=cal['source']['n'],nominal=cal['budget'],
            reserved=mom['held_back'] if mom else None,effective=mom['effective'] if mom else None,
            cluster_limit=cal['plans'][name]['rules']['cluster95']['limit'],
            np_weight=model['lambda'] if name=='NP-C' else None))
    return rec
