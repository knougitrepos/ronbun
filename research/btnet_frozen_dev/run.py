"""Use separate processes. Lock before any reserved read. Never retry a validation entry."""
from . import common as d
from .common import (c,H,S,T,N,V,FAMS,PFS,METHODS,GUARDS,ROLES,require,sha,read,write,rows,table,
                     now,log,info,listing,check_listing,marker,unique_write)
import sys,time,os,platform
from importlib import metadata
import numpy as np
from threadpoolctl import threadpool_limits
from . import metrics as mt, ledger as lg
from research.btnet_reserve.preflight import verify_sources
from research.btnet_np import allocation as a, guard as g, evaluate as e
import torch

def environment():
    versions={k:metadata.version(k) for k in ['numpy','torch','scipy','threadpoolctl']}
    require(sys.version_info[:2]==(3,11) and not torch.cuda.is_initialized(),'CPU only')
    return dict(python=sys.executable,version=platform.python_version(),packages=versions,
                cuda_initialized=False,blas_threads=1,arch=platform.machine(),pid=os.getpid())
def provenance(cfg,env):
    m,record=verify_sources(c.settings())
    require(env['packages']==record['previous_versions'],'prior package versions')
    require(sha(H/'configs/experiments/btnet_np_dev_v1.json')==record['prior_settings'],'prior config')
    p=d.Prior(m)
    chain={}
    prev=None
    for name in ('preflight','inner','selection','safety','freeze'):
        chain[name]=p.receipt(name,prev)
        prev=p.step_hash(name)
    selection=chain['selection']['result']
    frozen=chain['freeze']['result']
    require(selection['training_ids']==dict(Kd=2000,fit=496) and
            not any(selection[k] for k in ['safety_used','heldout_used','official_used']),'training scope')
    require(not frozen['heldout_used'] and not frozen['official_used'] and frozen['ids']==320
            and frozen['n']==10929 and frozen['caps']['1']==91 and frozen['rule_count']==1344,'safety')
    prev_config=p.json('checks/parameters.json',chain['preflight'])
    require(all(prev_config['bootstrap'][k]==v for k,v in cfg['bootstrap'].items()) and
            cfg['target_fpir_pct'] in prev_config['target_pct'] and set(GUARDS)<=set(prev_config['guards'])
            and set(METHODS)<=set(prev_config['methods']),'existing cohort and parameters')
    selected=p.json('rules/selected.json',chain['selection'])
    old=p.json('rules/frozen.json',chain['freeze'])
    require(p.used['rules/selected.json']['sha256']==selection['selected'] and
            p.used['rules/frozen.json']['sha256']==frozen['frozen'],'rule lineage')
    record.pop('approval_scope')
    record['inputs_pinned_not_reread']=record.pop('inputs')
    record.update(stage3_scope='Local limited development replay of saved scores. No new face processing.',
       previous_steps={k:p.step_hash(k) for k in chain},selection=selection,freeze=frozen,
       duplicated_source_proof='original cross-role naming and duplicate-byte audit inherited',
       bootstrap=cfg['bootstrap'],development_only=True,
       stage2_manifest=cfg['stage2_sha'],stage2_decision=cfg['stage2_verdict'])
    return p,record,chain,selected,old

def init_run(start,env,sealed):
    V.mkdir(exist_ok=False)
    for sub in ('checks','rules','summary','private','provenance'):(V/sub).mkdir()
    write(V/'checks/begin.json',dict(started=start,contract=d.PRE,code_sha256=sealed,env=env,
                                    run_id=d.ID,source=c.NP_MANIFEST))
def freeze(cfg,env,sealed,access,then):
    start=now()
    p,rec,steps,sel,old=provenance(cfg,env)
    init_run(start,env,sealed)
    write(V/'provenance/lineage.json',rec)
    write(T/'04_provenance.json',dict(status='PASS',kst=now(),prior=rec['prior_sha256'],
          assignment=rec['selection']['training_ids'],held_open=False,safety_open=False,
          lineage=info(V/'provenance/lineage.json')))
    log('provenance',1,1,'Selection, historical chain, local research basis and environment verified.')
    rosters,summary,_=lg.ledger(p,cfg,'safety',steps['preflight'])
    q=lg.queries(p,'safety',rosters,steps['safety'])
    boot=cfg['bootstrap']
    draws=g.draws(rosters['safety']['identity'],boot['replicates'],boot['safety_seed'])
    ic=g.iid_cap(len(rosters['safety']['index']),1)
    require(ic==91,'iid ceiling')
    rules={}
    saf=[]
    for fam in FAMS:
        for pf in PFS:
            tag=a.key(fam,pf,1)
            b=mt.base(sel[tag])
            u=q[fam,pf,'safety']
            values=mt.residuals(b,u)
            opts={}
            hashes={}
            for name in METHODS:
                z,diagnostics=mt.safety_one(values[name],draws,ic,old[tag][name])
                opts[name]=z
                hashes[name]={}
                for guard in GUARDS:
                    h=mt.rule_hash(tag,b,name,guard,z[guard])
                    hashes[name][guard]=h
                    saf.append(dict(family=fam,profile=pf,target=1,method=name,guard=guard,
                        n=len(u),ids=320,nominal=len(u)//100,**z[guard],**diagnostics[guard],
                        rule_sha256=h))
            rules[tag]=dict(base=b,guards=opts,hashes=hashes)
            log('freeze',len(saf),48,f'{fam} {pf} exact with archived offsets and exhaustive cap check')
    require(len(saf)==48 and all(r['fp']<=r['limit']<=109 for r in saf),'safety matrix')
    table(V/'summary/safety.csv',saf)
    pack=dict(blocks=rules,run=d.ID,preseal=d.PRE,code=sealed,prior_manifest=c.NP_MANIFEST,
             basis_sha=p.used['rules/selected.json']['sha256'],offset_source=p.used['rules/frozen.json']['sha256'],
             safety_pins={k:v for k,v in p.used.items() if k in d.SCORES['safety']},
             parameters=cfg,protocol='B',real_validation_seen_in_this_run=False)
    h=write(V/'rules/frozen.json',pack)
    require(d.code_check()==sealed and not torch.cuda.is_initialized(),'code or CPU changed')
    receipt=dict(status='PASS',at=now(),elapsed_s=time.monotonic()-then,n_rules=48,rule_sha256=h,
          preseal=d.PRE,code=sealed,held_opened=False,safety=summary[0],inputs=p.used,io=access.record(),
          provenance_pins=steps['preflight']['artifacts'],artifacts=listing([V/'checks/begin.json',
          V/'provenance/lineage.json',V/'rules/frozen.json',V/'summary/safety.csv']))
    seal=write(V/'checks/freeze.json',receipt)
    marker(V/'FROZEN',seal)
    write(T/'04_frozen.json',dict(status='PASS',at=now(),rules=48,receipt=seal,frozen=h,held_inputs=0))
    print('FROZEN',seal,'rules',h,'seconds',round(receipt['elapsed_s'],3))
def verify_lock(cfg,seal):
    f=read(V/'checks/freeze.json')
    pin=sha(V/'checks/freeze.json')
    require(pin==read(T/'04_frozen.json')['receipt']==(V/'FROZEN').read_text('ascii').strip() and
            f['code']==seal and f['preseal']==d.PRE and f['status']=='PASS' and not f['held_opened'],'freeze chain')
    check_listing(f['artifacts'])
    rules=read(V/'rules/frozen.json')
    require(sha(V/'rules/frozen.json')==f['rule_sha256']==read(T/'04_frozen.json')['frozen'] and
            rules['code']==seal and rules['parameters']==cfg and rules['prior_manifest']==c.NP_MANIFEST,
            'locked thresholds')
    for fam in FAMS:
        for pf in PFS:
            key=a.key(fam,pf,1)
            b=rules['blocks'][key]
            for method in METHODS:
                for guard in GUARDS:
                    require(mt.rule_hash(key,b['base'],method,guard,b['guards'][method][guard])==
                            b['hashes'][method][guard],'rule digest')
    return f,rules['blocks'],pin

def holdout(cfg,env,sealed,access,then):
    f,blocks,pin=verify_lock(cfg,sealed)
    require(env['packages']==read(V/'checks/begin.json')['env']['packages'],'toolchain')
    p=d.Prior(c.selected_pins())
    # No prior validation receipt, roster including held rows or previous B decisions above this point.
    entered=write(V/'checks/validation.entered.json',dict(at=now(),freeze_receipt=pin,env=env,once=True))
    log('validation',0,48,'Exclusive entry after verified freeze. No retry.')
    step=p.receipt('validation',p.step_hash('freeze'))
    rosters,partition,src=lg.ledger(p,cfg,'validation',dict(artifacts=f['provenance_pins']),f['safety'])
    table(V/'summary/partition.csv',partition)
    q=lg.queries(p,'validation',rosters,step)
    log('ledger',12,12,'Reserved score and feature digests, folds, keys, source positions and mate links verified.')
    results=compute(cfg,q,rosters,blocks,verbose=True)
    conditions,branches,paired,other,decision,archive=results
    for name,data in [('conditions',conditions),('branches',branches),('guard_cost',paired),('method_contrasts',other)]:
        table(V/'summary'/(name+'.csv'),data)
    write(V/'checks/decision.json',decision)
    unique_write(V/'private/events.npz',**archive)
    filelist=[V/'checks/validation.entered.json',V/'checks/decision.json',V/'private/events.npz',
             *(V/'summary'/f'{name}.csv' for name in ['conditions','branches','guard_cost','method_contrasts','partition'])]
    require(d.code_check()==sealed and not torch.cuda.is_initialized(),'code or GPU changed')
    rec=dict(status='PASS',at=now(),elapsed_s=time.monotonic()-then,freeze_receipt=pin,code=sealed,
       validation_entry=entered,visit_count=1,holdout_files=12,roster_rows_without_P=len(src),
       inherited_P=cfg['roles']['P'],zero_crossing_inner=True,source_overlaps=0,joined_roles=['Gd','Kd'],
       conditions=len(conditions),guards=len(paired),comparisons=len(other),branches=len(branches),primary=decision,
       io=access.record(),inputs=p.used,artifacts=listing(filelist))
    out=write(V/'checks/evaluation.json',rec)
    marker(V/'EVALUATED',out)
    write(T/'05_evaluated.json',dict(status='PASS',at=now(),receipt=out,entry=entered,primary=decision,
            count=48,no_reentry=True))
    print('EVALUATED',out,'primary',decision,'seconds',round(rec['elapsed_s'],3))

def compute(cfg,q,rosters,blocks,verbose=False):
    b=cfg['bootstrap']
    kp=e.Panel(q['FT','PQ64','Kd'],b['replicates'],b['validation_known_seed'])
    up=e.Panel(q['FT','PQ64','fit'],b['replicates'],b['validation_unknown_seed'])
    u_br,k_br=[rosters[role]['branch'] for role in ROLES]
    archive=dict(u_id=up.cluster.astype(np.uint16),k_id=kp.cluster.astype(np.uint16),
                 u_branch=u_br.astype(np.uint8),k_branch=k_br.astype(np.uint8))
    flags={key:[] for key in ['u','k','ut','kt','eligible']}
    allrows,branches,paired,other=[],[],[],[]
    primary=None
    for fam in FAMS:
        for pf in PFS:
            key=a.key(fam,pf,1)
            rule=blocks[key]
            k,u=q[fam,pf,'Kd'],q[fam,pf,'fit']
            rk=mt.residuals(rule['base'],k)
            ru=mt.residuals(rule['base'],u)
            frame,idx={},{}
            for m in METHODS:
                for guard in GUARDS:
                    index=len(allrows)
                    opt=rule['guards'][m][guard]
                    events=mt.events(ru[m],rk[m],k.eligible,opt['offset'])
                    row,trace,by=mt.fixed_row(index,fam,pf,m,guard,rule,events,k,kp,up,u_br,k_br)
                    idx[m,guard]=index
                    frame[m,guard]=trace
                    allrows.append(row)
                    branches.extend(by)
                    for name,arr in events.items():flags[name].append(arr)
                    flags['eligible'].append(k.eligible)
                paired.append(mt.paired_contrast(fam,pf,m,'cluster95',m,'empirical',frame,idx))
                if [fam,pf,m]==cfg['primary']:
                    primary=mt.decision(allrows[idx[m,'cluster95']],allrows[idx[m,'empirical']])
            for m,control in cfg['secondary']:
                for guard in GUARDS:
                    other.append(mt.paired_contrast(fam,pf,m,guard,control,guard,frame,idx))
            if verbose:log('validation',len(allrows),48,f'{fam} {pf} locked B complete')
    require((len(allrows),len(branches),len(paired),len(other))==(48,192,24,32) and primary is not None,'matrix')
    archive.update({k:np.packbits(np.stack(v),axis=1) for k,v in flags.items()})
    return allrows,branches,paired,other,primary,archive

def main():
    stage=sys.argv[1]
    require(stage in ['freeze','evaluate','audit'],'phase')
    then=time.monotonic()
    env=environment()
    if stage=='audit':from .audit import audit
    with threadpool_limits(limits=1,user_api='blas'):
        io=d.IO(stage).install()
        cfg=d.settings()
        d.stage2(cfg)
        seal=d.code_check()
        if stage=='freeze':freeze(cfg,env,seal,io,then)
        elif stage=='evaluate':holdout(cfg,env,seal,io,then)
        else:audit(cfg,env,seal,io,then)
if __name__=='__main__':
    try:main()
    except Exception:
        d.exception('stage3')
        raise
