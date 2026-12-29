"""Frozen and retrospective events. No calls to retrieval, parameter selection or calibration."""
import numpy as np
from .common import (Y,NU,NK,KEYS,SELECT,PFS,FAMS,METHODS,GUARDS,ROUTES,load,save,table,cond,
    read,log,order,require,digest,sha)
from .methods import eligible,event_panel,pack,unpack
def mapping():return load(Y/'private/mapping.npz')
def load_rank(key):return load(Y/'private'/('rank_'+key.rsplit('_',1)[0]+'.npz'))['rank']
def decisions(key,protocol):
    z=load(Y/'private'/f'{protocol}_{key}.npz')
    return unpack(z,NU,NK)
def count_row(nu,nk,fp,tp,rankfail,equ,eqk,t,scope='all'):
    require(0<=fp<=nu and 0<=tp<=nk-rankfail and 0<=equ<=fp and 0<=eqk<=tp,'event bounds')
    cap=nu*t//100
    met=(fp*100<=nu*t)if nu and scope!='branch'else None
    return dict(n_u=nu,n_k=nk,fp=fp,tp=tp,fpir_pct=100*fp/nu if nu else None,tpir_pct=100*tp/nk if nk else None,
        budget=cap if met is not None else None,fp_minus_budget=fp-cap if met is not None else None,
        target_met=met,positive_met=met and tp>0 if met is not None else None,rank_fail=rankfail,
        threshold_fail=nk-rankfail-tp,tie_u=equ,tie_k_top20=eqk)
def stats(key,pr,events,rank,masku=None,maskk=None,scope='all',branch='ALL'):
    ok=eligible(rank)
    if masku is None:masku=np.ones(events['fp'].shape[1],dtype=bool)
    if maskk is None:maskk=np.ones(len(rank),dtype=bool)
    n_u,n_k=int(masku.sum()),int(maskk.sum());rf=int((maskk&~ok).sum())
    require(not events['tp'][:,~ok].any(),'true identity required')
    out=[]
    for i,(m,g) in enumerate(order(key,pr)):
        vals=[int(np.count_nonzero(events[k][i]&mask))for k,mask in
              [('fp',masku),('tp',maskk),('eq_u',masku),('eq_k',maskk)]]
        row=cond(key,m,g)
        out.append(dict(protocol=pr,**row,scope=scope,branch=branch,
                 **count_row(n_u,n_k,*vals[:2],rf,*vals[2:],row['target_pct'],scope)))
    return out

def summarize_main(b):
    def row(m,g):
        rr=[r for r in b if (r['family'],r['profile'],r['target_pct'],r['method'],r['guard'])==('FT','PQ64',1,m,g)]
        require(len(rr)==1,'primary row')
        return rr[0]
    empirical,cluster,select=[row('FBCC',g) for g in ['empirical','cluster95','selective']]
    contrasts=[]
    for g in ('cluster95','empirical'):
        n=row('NP-C',g)
        for other in [row('C',g),select]:
            contrasts.append(dict(guard=g,reference=other['method'],ref_guard=other['guard'],fp=n['fp'],tp=n['tp'],
             fp_ref=other['fp'],tp_ref=other['tp'],both_eligible=bool(n['positive_met']and other['positive_met']),
             delta_fp=n['fp']-other['fp'],delta_tp=n['tp']-other['tp']))
    return dict(primary='FT PQ64 1% NP-C cluster95 vs C cluster95 and FBCC selective',protocol='B',
        n_u=NU,n_k=NK,limit=NU//100,comparisons=contrasts,conditional_only=True,diagnostic_used=False,
        selective=dict(fp=select['fp'],tp=select['tp'],met=select['target_met'],retention_pct=100*select['tp']/empirical['tp']
        if empirical['tp']else None,keep99=empirical['tp']>0 and 100*select['tp']>=99*empirical['tp'],
        fp_diff_cluster=select['fp']-cluster['fp'],tp_diff_cluster=select['tp']-cluster['tp']),
        goal_pair_both_eligible=all(x['both_eligible'] for x in contrasts[:2]),reselected=False,
        inference='descriptive, historical official cohort, no prospective guarantee')

def run_panel(z,pr):
    from .common import write
    b=read(Y/'rules/frozen.json');meta=mapping()
    paths=[];conditions=[];cuts=[];miss=[]
    for i,key in enumerate(KEYS):
        residuals=load(Y/'private'/f'residual_{key}.npz')
        rank=load_rank(key)
        panel,params=event_panel(key,pr,b[key],residuals['U'],residuals['K'],meta['bu'],meta['bk'],rank)
        paths.append(save(Y/'private'/f'{pr}_{key}.npz',**pack(panel)))
        vals=stats(key,pr,panel,rank);conditions.extend(vals)
        for v,h in zip(vals,params,strict=True):
            cuts.append(dict(protocol=pr,**cond(key,v['method'],v['guard']),**h,
               hex=float(h['offset']).hex()if h['offset']is not None else None,
               common_gap=v['budget']-h['common']if pr=='A'else None,
               block_sha256=digest(b[key])))
        if key not in SELECT:
            miss.append(dict(protocol=pr,**cond(key,'FBCC' if pr=='B'else 'selective','selective'if pr=='B'else 'matched'),
                  measurement='N/A',reason='No immutable stage6 selective rule for this block'))
        if (i+1)%4==0:log('fixed'if pr=='B'else 'matched',i+1,len(KEYS),key.rsplit('_',1)[0]+' count='+str(len(conditions)))
    require(len(conditions)==z['expected'][pr]and len(miss)==28,'panel cardinality')
    paths.extend(table(Y/'summary'/f'{pr}_{name}.csv',data)for name,data in [('core',conditions),('thresholds',cuts),('NA',miss)])
    result=dict(protocol=pr,conditions=len(conditions),omitted_selective=len(miss),
             passed=sum(r['positive_met']for r in conditions) if pr=='B'else None,
             k=NK,u=NU,blocks=len(KEYS))
    if pr=='B':
        d=summarize_main(conditions)
        p=Y/'checks/primary_B.json';write(p,d);paths.append(p);result['primary']=d
    else:
        result['B_unchanged']=sha(Y/'checks/fixed.json')
        result['matched_block_underfill']=len({(r['family'],r['profile'],r['target_pct']) for r in conditions if r['fp']<r['budget']})
    return paths,result
def fixed(z):return run_panel(z,'B')
def matched(z):return run_panel(z,'A')
def summaries(z):
    mp=mapping();res=[];dedup=[];full=[]
    for pr in ('B','A'):
        for key in KEYS:
            e=decisions(key,pr);rank=load_rank(key)
            h=stats(key,pr,e,rank)
            chk=[]
            for branch in ROUTES:
                a=stats(key,pr,e,rank,mp['bu']==branch,mp['bk']==branch,'branch',branch)
                chk.append(a);res.extend(a)
            d=stats(key,pr,e,rank,mp['du'],mp['dk'],'existing_nondup')
            for i,v in enumerate(h):
                require(all(v[k]==sum(p[i][k]for p in chk)for k in ('n_u','n_k','tp','fp','rank_fail','threshold_fail','tie_u','tie_k_top20')),'route sums')
                alt=d[i];require(alt['n_u']==121518 and alt['n_k']==60295,'nondup')
                alt.update(excluded_fp=v['fp']-alt['fp'],excluded_tp=v['tp']-alt['tp'],fpir_change_pp=alt['fpir_pct']-v['fpir_pct'],
                      tpir_change_pp=alt['tpir_pct']-v['tpir_pct'],unchanged_cut=True)
            dedup.extend(d);full.extend(h)
        log('summaries',len(full),776,'branch and fixed-mask sensitivity '+pr)
    require(len(res)==z['expected']['branches']and len(dedup)==len(full)==776,'summaries')
    paths=[table(Y/'summary'/n,r)for n,r in [('branches_count.csv',res),('nondup_same_cut.csv',dedup),('counts.csv',full)]]
    return paths,dict(conditions=len(full),branch_rows=len(res),sensitivity_rows=len(dedup))
