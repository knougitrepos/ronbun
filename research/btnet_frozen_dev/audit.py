"""Read only the new bitsets and historical B decisions, never held scores or exact identifiers."""
from . import common as d
from .common import c,V,T,FAMS,PFS,METHODS,GUARDS,BR,require,read,write,sha,now,rows,table,log
import numpy as np
import itertools,time,math

def check_close(x,y,label):
    a,b=float(x),float(y)
    require(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-11,label)
def unpack(events,kind,n):
    a=events[kind]
    require(a.shape==(48,(n+7)//8) and a.dtype==np.uint8,'packed shape '+kind)
    full=np.unpackbits(a,axis=1)
    require(not full[:,n:].any(),'padding')
    return full[:,:n].astype(bool)
def boot(events,ids,m,reps,seed):
    """Independent direct row-index draws. No production weight/count matrix."""
    require(np.array_equal(np.unique(ids),np.arange(m)) and len(ids)==events.shape[1],'cluster ids')
    sampled=np.random.default_rng(seed).integers(0,m,(reps,m))
    sizes=np.bincount(ids,minlength=m)
    n=sizes[sampled].sum(axis=1)
    counts=np.stack([np.bincount(ids[b],minlength=m) for b in events])
    sims=np.stack([100.*v[sampled].sum(axis=1)/n for v in counts])
    return counts,sizes,sims
def verify_ci(sim,row,lo,hi):
    a,b=np.percentile(sim,[2.5,97.5])
    check_close(a,row[lo],lo)
    check_close(b,row[hi],hi)
def compare_pair(r,ev,sims,conditions):
    x=int(r['index'])
    y=int(r['reference_index'])
    lhs=conditions[x]
    rhs=conditions[y]
    require((lhs['family'],lhs['profile'],lhs['target'])==(rhs['family'],rhs['profile'],rhs['target'])
             ==(r['family'],r['profile'],r['target']),'paired cohort')
    require((lhs['method'],lhs['guard'],rhs['method'],rhs['guard'])==
             (r['method'],r['guard'],r['reference'],r['reference_guard']),'pair indexing')
    for key,name,gain,loss,lo,hi in [('k','tp','gained','lost','ci_low_pp','ci_high_pp'),
                      ('u','fp','added_fp','removed_fp','fp_ci_low_pp','fp_ci_high_pp')]:
        a,b=ev[key][[x,y]]
        plus=int(np.count_nonzero(a>b))
        minus=int(np.count_nonzero(a<b))
        require(plus==int(r[gain]) and minus==int(r[loss]) and plus-minus==int(r['delta_'+name])
            and int(a.sum())==int(r[name+'_new']) and int(b.sum())==int(r[name+'_ref']),'pair events')
        check_close(r['delta_'+name+'ir_pp'],100*(plus-minus)/len(a),'paired rate')
        verify_ci(sims[key][x]-sims[key][y],r,lo,hi)
        if lhs['method']==rhs['method']:require(plus==0,'nested guard')
    new,old=int(lhs['tp']),int(rhs['tp'])
    if old:check_close(100*new/old,r['tp_ratio_pct'],'retention')
    else:require(r['tp_ratio_pct']=='','undefined TP ratio')
    require(r['retained_99']==str(bool(old and 100*new>=99*old)),'tp cost gate')
    require(r['both_met']==str(max(int(lhs['fp']),int(rhs['fp']))<=122),'pair met')
def check_rows(cfg,conds,events,safety,branches,costs,pairs):
    keys=list(itertools.product(FAMS,PFS,METHODS,GUARDS))
    require(len(conds)==len(safety)==48 and len(branches)==192 and len(costs)==24 and len(pairs)==32,'tables')
    ev={k:unpack(events,k,n) for k,n in [('u',12221),('ut',12221),('k',20563),('kt',20563),('eligible',20563)]}
    require(not np.any(ev['kt']&~ev['k']) and not np.any(ev['ut']&~ev['u'])
       and not np.any(ev['k']&~ev['eligible']),'rank and equality inclusion')
    for idx in range(0,48,12):
        require((ev['eligible'][idx:idx+12]==ev['eligible'][idx]).all(),'rank invariance')
    sims={}
    for kind,m,measure,n in [('u',248,'fp',12221),('k',1000,'tp',20563)]:
        seed=26122603 if kind=='u' else 26122602
        counts,sizes,sims[kind]=boot(ev[kind],events[kind+'_id'],m,2000,seed)
        require(len(sizes)==m and sizes.sum()==n,'cluster denominator')
        for i,r in enumerate(conds):
            v=counts[i]
            hit=int(v.sum())
            require(int(r['n_'+kind])==n and int(r[measure])==hit and int(r['index'])==i,'totals')
            check_close(r[measure+'ir_pct'],100*hit/n,'rates')
            check_close(r[measure+'ir_macro'],100*(v/sizes).mean(),'macro')
            verify_ci(sims[kind][i],r,measure+'ir_lo',measure+'ir_hi')
            if kind=='u':
                require(int(r['fp_max_one_id'])==max(v) and int(r['fp_top5'])==sum(sorted(v)[-5:])
                  and int(r['fp_contributing_ids'])==np.count_nonzero(v),'concentration')
                require(int(r['fp_budget'])==122 and r['target_met']==str(hit<=122),'integer threshold')
            require(set(np.unique(events[kind+'_branch']))<=set(BR),'branch label')
    for i,(r,s) in enumerate(zip(conds,safety,strict=True)):
        require(tuple(r[k] for k in ['family','profile','method','guard'])==keys[i] and
            r['target']=='1' and r['rule_sha256']==s['rule_sha256'] and r['offset']==s['offset']
            and r['safety_fp']==s['fp'] and int(s['limit'])<=109 and int(s['fp'])<=int(s['limit'])
            and r['safety_pass_draws']==s['boot_pass'] and r['safety_cap']==s['limit'],'safety linkage')
        require(r['zero_both']==str(int(r['fp'])+int(r['tp'])==0) and
           r['observed_met_positive']==str(int(r['fp'])<=122 and int(r['tp'])>0),'nondegenerate success')
        require(int(r['tie_u'])==ev['ut'][i].sum() and int(r['tie_k_top20'])==ev['kt'][i].sum(),'threshold ties')
        rank=ev['eligible'][i]
        require(int(r['rank_fail'])==20563-rank.sum() and int(r['threshold_fail'])==rank.sum()-int(r['tp']),
           'failure accounting')
        for b,split in zip(BR,branches[4*i:4*(i+1)],strict=True):
            require(int(split['index'])==i and int(split['branch'])==b,'branch mapping')
            for key,tag in [('u','fp'),('k','tp')]:
                mask=events[key+'_branch']==b
                hits=int(ev[key][i,mask].sum())
                n=int(mask.sum())
                require(int(split[tag])==hits and int(split['n_'+key])==n,'branch counts')
                if n:check_close(split[tag+'ir_pct'],100*hits/n,'branch rate')
                else:require(split[tag+'ir_pct']=='','unobserved branch')
            require(int(split['rank_fail'])==np.count_nonzero(mask&~rank)
                 and int(split['threshold_fail'])==np.count_nonzero(mask&rank&~ev['k'][i]),'branch miss categories')
    expected={(f,p,m,'cluster95',m,'empirical') for f,p,m in itertools.product(FAMS,PFS,METHODS)}
    expected.update((f,p,m,g,c0,g) for f,p,(m,c0),g in itertools.product(FAMS,PFS,cfg['secondary'],GUARDS))
    observed={(r['family'],r['profile'],r['method'],r['guard'],r['reference'],r['reference_guard'])
              for r in costs+pairs}
    require(observed==expected,'prespecified comparisons')
    for r in costs+pairs:compare_pair(r,ev,sims,conds)
    return keys,ev

def history(p,conds,events,keys):
    fixed=p.receipt('fixed',p.step_hash('validation'))
    order=p.json('checks/parameters.json')['methods']
    require(len(order)==len(set(order))==14 and set(METHODS)<=set(order),'historical row indexing')
    old=p.csv('summary/B_conditions.csv',fixed)
    prev={(r['family'],r['profile'],r['method'],r['guard']):r for r in old
        if r['target']=='1' and (r['family'],r['profile'],r['method'],r['guard']) in keys}
    require(len(prev)==48,'history selection')
    comparisons=0
    for i,key in enumerate(keys):
        ref=prev[key]
        for k,v in conds[i].items():
            if k not in ref:continue
            if v!=ref[k]:check_close(v,ref[k],'historical value '+k)
            comparisons+=1
        require({'tp','fp','target_met','fpir_lo','tpir_hi','offset','rank_fail','threshold_fail'}<=ref.keys(),
                'historical fields')
    n=0
    for f,pf,g in itertools.product(FAMS,PFS,GUARDS):
        q=p.data(f'private/decision_B_{f}_{pf}_1_{g}.npz',fixed)
        for m in METHODS:
            i=keys.index((f,pf,m,g))
            for channel in ('k','u'):
                require(np.array_equal(events[channel][i],q[channel][order.index(m)]),'archived bits')
                n+=int(conds[i]['n_'+channel])
    return comparisons,n
def audit(cfg,env,sealed,access,then):
    r=read(V/'checks/evaluation.json')
    receipt=sha(V/'checks/evaluation.json')
    require(r['status']=='PASS' and r['code']==sealed and (V/'EVALUATED').read_text('ascii').strip()==receipt
        ==read(T/'05_evaluated.json')['receipt'] and r['visit_count']==1
        and r['freeze_receipt']==sha(V/'checks/freeze.json')==read(T/'04_frozen.json')['receipt'],'evaluation lock')
    check_listing(r['artifacts'])
    check_listing(read(V/'checks/freeze.json')['artifacts'])
    require(all(r['io']['prior_opens'].get(k)==1 for k in d.SCORES['validation']),'one pass')
    data=d.read_np(V/'private/events.npz')
    conditions,safety,branches,guards,other=[rows(V/'summary'/f'{name}.csv') for name in
                  ('conditions','safety','branches','guard_cost','method_contrasts')]
    keys,ev=check_rows(cfg,conditions,data,safety,branches,guards,other)
    log('audit',1,2,'Independent counts, cluster draws, branches and 56 paired comparisons verified.')
    old,new=[conditions[keys.index(('FT','PQ64','FBCC',g))] for g in GUARDS]
    tests=[int(new['fp'])<=122,int(old['fp'])>=123,min(int(old['tp']),int(new['tp']))>=1,
             all(math.isfinite(float(x['offset'])) for x in [old,new]),int(old['tp'])>0 and
             int(old['tp'])-int(new['tp'])<=int(old['tp'])//100]
    decision=read(V/'checks/decision.json')
    require(list(decision['criteria'].values())==tests and decision['result']==
             ('SUPPORT_REPLACEMENT' if all(tests) else 'NOT_ADOPTED') and decision==r['primary'],'adoption rule')
    prior=d.Prior(c.selected_pins())
    cells,n=history(prior,conditions,data,keys)
    require(n==48*(12221+20563),'prior parity coverage')
    summary=dict(status='PASS',at=now(),elapsed_s=time.monotonic()-then,code=sealed,evaluation_sha=receipt,
        env=env,scope='Independent aggregate checks from events and parity with historical predictions',
        primary=decision,previous_rows=48,previous_fields=cells,events_bitwise_identical=n,
        mismatches=0,independent_conditions=48,bootstrap_count=2000,ci_pairs=56,by_branch=192,
        queries_reprocessed=0,stage2_reserve_used=False,prior_files=prior.used,
        io=access.record(),input_scores_reopened=False,holdout_visits=1,official=False)
    pin=write(V/'checks/audit.json',summary)
    write(T/'06_audit.json',dict(status='PASS',at=now(),receipt=pin,fields=cells,event_bits=n))
    log('audit',2,2,'Historical B conditions and bit-level parity verified.')
    print('AUDITED',pin,cells,'fields',n,'event decisions',round(summary['elapsed_s'],3),'s')
