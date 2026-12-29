"""Risk grouping and offsets delegate directly to the sealed Stage 5 implementation."""
from .common import (require,pin_dict,ROUTES,B,A)
from research.btnet_selective import rule as policy
from research.btnet_reserve import methods as m
from research.btnet_reserve.analysis import routes
from research.btnet_np import allocation as a, guard as g
import numpy as np

def transfer_leg(src,dst,basis):
    require(not np.intersect1d(src.identity,dst.identity).size and not np.isin(src.fold,dst.fold).any()
         and not src.rank.any() and not dst.rank.any() and min(min(src.fold),min(dst.fold))>=0,'risk role')
    require(basis['base']=='FBCC','FBCC only')
    x,y=a.residual(src,basis),a.residual(dst,basis)
    require(np.isfinite(x).all() and np.isfinite(y).all(),'finite inner residual')
    offset=m.cut(x,len(x)//100)
    expected=max(0.,float(np.nextafter(np.sort(x)[-1-len(x)//100],np.inf)))
    require(offset==expected and 100*int((x>=offset).sum())<=len(x),'source cap')
    hits=y>=offset
    stats=policy.group_counts(dst,hits)
    evidence=dict(source=m.qsignature(src),destination=m.qsignature(dst),source_fp=int((x>=offset).sum()),
           offset=offset,destination_fp=int(hits.sum()),basis_pin=pin_dict(basis),by_route=stats)
    return evidence,dict(source=x,destination=y,accepted=hits,route=routes(dst),
                         cluster=np.unique(dst.identity,return_inverse=True)[1].astype(np.uint16))

def choose(directions,temp,res,E,C,boot,cfg,usable=True):
    require(len(directions)==2 and not temp.rank.any() and set(temp.fold)=={-2},'safety only')
    if not usable or not m.enough(temp,cfg) or E is None or C is None:
        return None,dict(reject_all=True,effective=False,offsets=None,mode='reject_support',
            bound=0,actual=0,draw_pass=None,cal_at_cut=None,empirical=E,cluster95=C)
    counts=[{int(k):v for k,v in s['by_route'].items()} for s in directions]
    risk=policy.risk_mask(counts,policy.group_counts(temp),cfg['minimum_each_training_direction_and_temp'])
    out=policy.search(res,routes(temp),risk,E,C,boot)
    return risk,out

def verify_select(q,r,mask,opt,boot):
    """Separate brute-force count at each attainable number and exact first rejection."""
    if opt['reject_all']:
        require(not opt['effective'] and opt['offsets'] is None,'support rejection')
        return dict(reject_all=True)
    branch=routes(q)
    ix,w,den=boot
    E,C=opt['empirical'],opt['cluster95']
    take=np.isin(branch,mask['high'])
    sparse=np.isin(branch,mask['unsupported'])
    bound=int(np.count_nonzero(r>=C))
    require(bound==opt['bound'] and E<=C and bound<=len(r)//100,'reference')
    def coverage(x):
        by=np.bincount(ix[x],minlength=w.shape[1])
        return int(np.count_nonzero(w.astype(np.int64,copy=False)@by<=den//100))
    outside=~take&(r>=np.where(sparse,C,E))
    target=(95*len(den)+99)//100
    fall=(not mask['high'] or int(outside.sum())>bound or coverage(outside)<target)
    if fall:
        require(opt['mode'].startswith('fallback_') and all(v==C for v in opt['offsets'].values()),'fallback')
        cursor=r>=C
    else:
        v=np.sort(r[take&(r>=E)])[::-1]
        want=None
        for n in range(min(len(v),bound-int(outside.sum())),-1,-1):
            if 0<n<len(v) and v[n-1]==v[n]:continue
            h=E if n==len(v) else float(np.nextafter(v[n],np.inf))
            cursor=outside|(take&(r>=h))
            if coverage(cursor)>=target:
                want=h;break
        require(want is not None and opt['mode']=='selective' and want==opt['high_threshold'],'maximal admissible tied prefix')
        by={str(b):float(C if b in mask['unsupported'] else want if b in mask['high'] else E) for b in ROUTES}
        require(by==opt['offsets'],'selective assignment')
    require(int(cursor.sum())==opt['actual'] and coverage(cursor)==opt['draw_pass']>=target
         and np.array_equal(cursor,r>=policy.offset_array(branch,opt['offsets'])),'coverage')
    return dict(fp=int(cursor.sum()),coverage=coverage(cursor),fallback=fall)

def decision(rows,prior):
    """No ranking of candidates, no A diagnostic, no auxiliary results."""
    trio={r['guard']:r for r in rows if (r['family'],r['profile'],r['method'])==('FT','PQ64','FBCC')}
    require(set(trio)=={'empirical','cluster95','selective'} and
            all((z['n_u'],z['n_k'])==(12221,20563)for z in trio.values()),'primary held denominator')
    e,c,s=[trio[k]for k in ('empirical','cluster95','selective')]
    gates=dict(prior_4_of_4=bool(prior),held_met=100*int(s['fp'])<=12221,
       positive_no_reject=all(not z['reject_all'] and z['tp']>0 and z['finite_rule'] for z in trio.values()),
       active=bool(s['effective']),empirical_misses=100*int(e['fp'])>12221,
       retain_99pct=e['tp']>0 and 100*int(s['tp'])>=99*int(e['tp']),recover_cluster=s['tp']>c['tp'])
    return dict(result='TRANSFER_SUPPORTED' if all(gates.values())else 'NOT_ADOPTED',criteria=gates,
       failed=[k for k,v in gates.items() if not v],budget=122,n_u=12221,n_k=20563,minimum_tp=(99*int(e['tp'])+99)//100,
       lost_vs_empirical=e['tp']-s['tp'],delta_tp_cluster=s['tp']-c['tp'],delta_fp_cluster=s['fp']-c['fp'],
       retained_pct=100*s['tp']/e['tp'] if e['tp'] else None,primary=['FT','PQ64','FBCC'],diagnostic_used=False,
       official=False,formal_guarantee=False,independent_confirmation=False)
def feature_signature(block,item):
    return pin_dict(dict(basis=block['base']['shape']['FBCC'],guard=item,predicate='residual >= route offset, genuine rank in 1..20'))
def fixed_masks(ru,rk,bu,bk,eligible,block):
    """Float64 comparisons preserve the source score order. No shortcut via top-1 mated scores."""
    require(eligible.dtype==np.bool_ and eligible.shape==bk.shape and np.isin(bu,ROUTES).all()and np.isin(bk,ROUTES).all(),'shape or route')
    dest={k:[]for k in ['fp','tp','ut','kt']}
    for name,guard in B:
        v,t=ru[name],rk[name]
        require(v.shape==bu.shape and t.shape==bk.shape and np.isfinite(v).all()and np.isfinite(t).all() and
                v.dtype==t.dtype==np.float64,'residual')
        if guard=='selective':
            opt=block['candidate']
            if opt['reject_all']:z1=z2=np.inf
            else:z1,z2=(policy.offset_array(b,opt['offsets']) for b in (bu,bk))
        else:
            z1=z2=block['guards'][name][guard]['offset']
            require(np.isfinite(z1) and z1>=0,'finite baseline')
        dest['fp'].append(v>=z1);dest['tp'].append(eligible&(t>=z2))
        dest['ut'].append(v==z1);dest['kt'].append(eligible&(t==z2))
    events={k:np.stack(v) for k,v in dest.items()}
    for key in ['fp','tp']:
        arr=events[key]
        require(not np.any(arr[1:-1:2]&~arr[:-1:2]) and not (arr[-1]&~arr[B.index(('FBCC','empirical'))]).any(),'empirical containment')
    return events

def a_inputs(ru,rk,bu,bk,opt):
    good=not opt['reject_all']
    def build(d,b):
        out=[d[name] for name,_ in A[:-1]]
        if good:out.append(d['FBCC']-(policy.offset_array(b,opt['offsets'])-opt['empirical']))
        return out
    return build(ru,bu),build(rk,bk)
def matched_masks(ru,rk,bu,bk,eligible,opt):
    x,y=a_inputs(ru,rk,bu,bk,opt)
    common,cuts=a.common_boundaries(x,len(bu)//100)
    out={k:[]for k in ('fp','tp','ut','kt')}
    for u,k,t in zip(x,y,cuts,strict=True):
        require(np.isfinite(u).all() and np.isfinite(k).all() and np.isfinite(t),'matched')
        out['fp'].append(u>=t);out['tp'].append(eligible&(k>=t))
        out['ut'].append(u==t);out['kt'].append(eligible&(k==t))
    require(all(int(a0.sum())==common for a0 in out['fp']),'common FP')
    if opt['reject_all']:
        for v in out.values():v.append(np.zeros_like(v[0]))
        cuts.append(None)
    return {k:np.stack(v)for k,v in out.items()},common,cuts
