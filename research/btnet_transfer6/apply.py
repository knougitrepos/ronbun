"""One exclusive holdout entry. B is immutable before the matched diagnostic."""
from . import common as x
from .common import (Y,U,N,c,f3,B,A,PRE,METHODS,PAIRS,read,write,require,rows,listing,table,
                     log,now,pin_dict,sha,unique_write)
from . import policy,calibrate
from research.btnet_frozen_dev import metrics as mt,ledger as lg
from research.btnet_np.allocation import key
import time,numpy as np

def exclusive(path,report):
    require(not path.exists(),'single entry already consumed')
    return write(path,report)
def pack(events):
    return {k:np.packbits(arr,axis=1,bitorder='little')for k,arr in events.items()}
def unpack(arr,n):
    require(arr.dtype==np.uint8 and arr.shape[1]==(n+7)//8,'unexpected width')
    x0=np.unpackbits(arr,axis=1,bitorder='little')
    require(not x0[:,n:].any(),'nonzero padding')
    return x0[:,:n].astype(bool)
def summary(f,pf,i,eligible,events,order,extra):
    fp,tp,tu,tk=(int(events[k][i].sum())for k in ['fp','tp','ut','kt'])
    u,k=events['fp'][i],events['tp'][i]
    nu,nk=len(u),len(k)
    rf=int((~eligible).sum())
    require(not (k&~eligible).any() and nk-rf-tp>=0,'top20 contract')
    return dict(family=f,profile=pf,method=order[i][0],guard=order[i][1],n_u=nu,n_k=nk,fp=fp,tp=tp,
       fpir_pct=100*fp/nu,tpir_pct=100*tp/nk,fp_budget=nu//100,met=fp<=nu//100,
       success_positive=fp<=nu//100 and tp>0 and not extra['reject_all'],rank_fail=rf,
       threshold_fail=nk-rf-tp,ties_u=tu,ties_k_top20=tk,**extra)
def fixed_rows(f,pf,b,eligible,events):
    out=[]
    for i,(method,g) in enumerate(B):
        sel=g=='selective'
        opt=b['candidate'] if sel else b['guards'][method][g]
        reject=bool(sel and opt['reject_all'])
        vals=[] if reject else list(opt['offsets'].values()) if sel else [opt['offset']]
        extra=dict(reject_all=reject,finite_rule=bool(vals and np.isfinite(vals).all()),effective=bool(sel and opt['effective']),
           safety_fp=opt['actual'] if sel else opt['fp'],safety_pass=opt['draw_pass'] if sel else opt['boot_pass'],
           rule_sha=b['candidate_sha'] if sel else b['hashes'][method][g])
        out.append(summary(f,pf,i,eligible,events,B,extra))
    return out
def fixed_panel(f,pf,b,u,k,nu=12221,nk=20563):
    require(len(u)==nu and len(k)==nk and set(u.fold)==set(k.fold)=={-1} and
           not u.rank.any() and np.all((k.rank>0)&(k.rank<=3000)),'held only')
    from research.btnet_reserve.analysis import routes
    bu,bk=(routes(q).astype(np.uint8)for q in (u,k))
    ru,rk=(mt.residuals(b['base'],q)for q in (u,k))
    events=policy.fixed_masks(ru,rk,bu,bk,k.eligible,b)
    payload=dict(u_id=np.unique(u.identity,return_inverse=True)[1].astype(np.uint16),
       k_id=np.unique(k.identity,return_inverse=True)[1].astype(np.uint16),u_branch=bu,k_branch=bk,
       rank=k.rank.astype(np.int16),res_u=np.stack([ru[n] for n in METHODS]),res_k=np.stack([rk[n] for n in METHODS]),**pack(events))
    return fixed_rows(f,pf,b,k.eligible,events),payload
def read_B(f,pf,lock):
    tag=key(f,pf,1)
    path='private/B_'+tag+'.npz'
    b=f5blob(path,lock)
    require(set(b)=={'res_u','res_k','rank','u_id','k_id','u_branch','k_branch','fp','tp','ut','kt'},'B schema')
    return b
def f5blob(path,lock):
    return f3.npread(x.f5.blob(Y,path,lock['files']))
def residuals(z):
    return tuple({m:z['res_'+role][i]for i,m in enumerate(METHODS)}for role in ('u','k'))
def matched_panel(f,pf,b,data):
    eligible=(data['rank']>=1)&(data['rank']<=20)
    events,common,cuts=policy.matched_masks(*residuals(data),data['u_branch'],data['k_branch'],eligible,b['candidate'])
    results=[]
    for i,h in enumerate(cuts):
        valid=h is not None
        extra=dict(eligible_A=valid,common_fp=common if valid else None,cut=h,
                   tie_gap=len(data['u_branch'])//100-common if valid else None,reject_all=not valid)
        results.append(summary(f,pf,i,eligible,events,A,extra))
    return results,pack(events)
def evaluate(z,env,io,seal,then):
    pack0,pin=calibrate.check_lock(z,seal)
    proof=read(Y/'provenance/lineage.json')
    require(env['libraries']==proof['previous_versions'] and not io.seen,'pre-entry')
    entry=Y/'checks/validation.entered.json'
    edge=exclusive(entry,dict(at=now(),code=seal,freeze=pin,preseal=PRE,env=env,single_pass=True,no_reentry=True))
    io.ready=True
    log('B',0,52,'Entered once after verified freeze. No previous held results available.',pid=env['pid'])
    prior=f3.Prior(c.selected_pins())
    held=prior.receipt('validation',prior.step_hash('freeze'))
    meta,parts,src=lg.ledger(prior,z,'validation',dict(artifacts=proof['pre_artifacts']),pack0['safety_membership'])
    table(Y/'summary/partition.csv',parts)
    q=lg.queries(prior,'validation',meta,held)
    log('keys',12,12,'Held file pins, role partitions, gallery mates and source order matched.')
    paths=[entry,Y/'summary/partition.csv']
    total=[]
    for f,pf in PAIRS:
        tag=key(f,pf,1)
        b=pack0['blocks'][tag]
        rr,bits=fixed_panel(f,pf,b,q[f,pf,'fit'],q[f,pf,'Kd'])
        require(np.array_equal(bits['u_branch'],meta['fit']['branch']) and np.array_equal(bits['k_branch'],meta['Kd']['branch']),'route mismatch')
        p=Y/'private'/('B_'+tag+'.npz');unique_write(p,**bits);paths.append(p)
        total.extend(rr)
        log('B',len(total),52,tag+' single application persisted',elapsed_s=round(time.monotonic()-then,3))
    require(len(total)==52 and len(src)==168661,'held matrix')
    decision=policy.decision(total,True)
    require(list(decision['criteria'])==z['gates'],'decision schema')
    paths.extend([Y/'summary/B_core.csv',Y/'checks/decision.json'])
    table(paths[-2],total);write(paths[-1],decision)
    require(x.code_check()==seal and not (Y/'A_LOCKED').exists(),'B gate')
    key0=x.receipt('B_locked',dict(preseal=PRE,code=seal,env=env,files=listing(paths),freeze=pin,entry=edge,decision=decision,
        visits=1,n=52,NP_files=prior.used,rows_without_P=len(src),access=io.record(),A_used=False,
        held_only=True,elapsed_s=time.monotonic()-then),'B_LOCKED','06_B.json')
    print('B_LOCKED',key0,decision,flush=True)
def lockB(z,seal):
    pack0,pin=calibrate.check_lock(z,seal)
    rec,k=x.load_receipt('B_locked','B_LOCKED','06_B.json',seal)
    require(rec['freeze']==pin and not rec['A_used'] and rec['visits']==1 and rec['decision']==read(Y/'checks/decision.json')
             and rec['entry']==sha(Y/'checks/validation.entered.json'),'B lock')
    return pack0,rec,k
def matched(z,env,io,seal,then):
    blocks,locked,bpin=lockB(z,seal)
    enter=Y/'checks/A.entered.json'
    exclusive(enter,dict(B_pin=bpin,at=now(),purpose='descriptive matched FP diagnostic'))
    paths=[enter];total=[]
    for f,pf in PAIRS:
        tag=key(f,pf,1)
        data=read_B(f,pf,locked)
        rr,bits=matched_panel(f,pf,blocks['blocks'][tag],data)
        p=Y/'private'/('A_'+tag+'.npz');unique_write(p,**bits);paths.append(p)
        total.extend(rr)
        log('A',len(total),28,tag+' paired FP diagnostic only',fp=rr[0]['fp'])
    paths.append(Y/'summary/A_core.csv');table(paths[-1],total)
    require(lockB(z,seal)[2]==bpin and len(total)==28,'A lock')
    key0=x.receipt('A_locked',dict(preseal=PRE,code=seal,env=env,files=listing(paths),B_pin=bpin,n=len(total),
               access=io.record(),decision_changed=False,elapsed_s=time.monotonic()-then),'A_LOCKED','06_A.json')
    print('A_LOCKED',key0,flush=True)
