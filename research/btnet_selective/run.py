"""Use plan (default), freeze, then validate. No automatic promotion beyond inner evaluation."""
from . import common as d
from .common import (Y,U,N,R,S,PRE,SEAL,FAMS,PFS,PAIR,METHODS,B,A,require,info,list_info,
                     pinned,sha,digest,write,read,table,now,log,marker,export)
import sys,os,time,platform,math
from importlib.metadata import version
import numpy as np
from threadpoolctl import threadpool_limits
from . import rule as r, panels as pn
from research.btnet_reserve import methods as m, analysis as legacy
from research.btnet_np import allocation as a
import torch
ORDER_A=[(name,'matched')for name in A]

def assert_phase(io,stage):
    expected=d.source_files(stage)
    required={root.name+'/'+k for root,keys in zip((N,R),expected)for k in keys}
    require(set(io.count)==required,'input coverage '+str(set(io.count)^required))
    require(not torch.cuda.is_initialized(),'unexpected GPU use')
    return io.report()
def charge(mark,duration):
    return dict(phase=mark,elapsed_s=time.monotonic()-duration,at=now())
def frozen_tag(family,profile,v):
    return f'{family}_{profile}_v{v}'
def body(meta,tag):
    return d.legacy('rules/'+tag+'.json',meta)
def freeze(z,source,metadata,seal,env,io,clock):
    require(not Y.exists(),'destination exists')
    Y.mkdir(exist_ok=False)
    for name in ['checks','rules','summary','private','provenance']:(Y/name).mkdir()
    write(Y/'checks/start.json',dict(at=now(),id=d.ID,env=env,preseal=PRE,code=seal,spec=z))
    log('freeze',0,16,'Training and temporary non-mated rows only. No previous event bits.',pid=os.getpid())
    riskrows=[];summary=[];pins={}
    at=time.monotonic()
    for fam in FAMS:
        for pf,u in pn.rotations(source,fam,'fit'):
            for sp in z['splits']:
                v=sp['check'];key=frozen_tag(fam,pf,v)
                train,temp=pn.only_training(u,sp)
                old=body(metadata,key)
                require(old['split']==sp and old['key']==dict(family=fam,profile=pf,fold=v),'rotation tag')
                spec=r.calibrate(train,temp,sp,r.only_fbcc(old),old['calibration'],z)
                spec.update(sealed_at=now(),key=old['key'],split=sp,train=m.qsignature(train),temp=m.qsignature(temp),
                     training_rule_pin=metadata['rules/'+key+'.json']['sha256'],code=seal,source=z['stage2'],
                     used_validation=False,used_mated=False,used_official=False)
                g=spec['guard'];mask=spec['risk']
                pins[key]=write(Y/'rules'/(key+'.json'),spec)
                rec=dict(**old['key'],fit='+'.join(map(str,sp['fit'])),temp=sp['temp'],n_temp=len(temp),
                         high=','.join(map(str,mask['high'])) if mask else '',
                         unsupported=','.join(map(str,mask['unsupported']))if mask else '',
                         mode=g['mode'],effective=g['effective'],cluster_bound=g['bound'],
                         selective_cal_fp=g['actual'],passes=g['draw_pass'],tie_temp=g.get('cal_at_cut'),
                         E=g.get('empirical'),Cg=g.get('cluster95'),
                         **{f'd{b}':g['offsets'][str(b)]if g['offsets']else None for b in d.ROUTES},rule_sha=pins[key])
                summary.append(rec)
                if mask:
                    for t in mask['rows']:riskrows.append(dict(**old['key'],**t))
                else:
                    for b in d.ROUTES:riskrows.append(dict(**old['key'],branch=b,group='ineligible'))
            elapsed=time.monotonic()-at
            log('freeze',len(pins),16,f'{fam} {pf}',elapsed_s=round(elapsed,3),eta_s=round(elapsed*(16-len(pins))/len(pins),2))
    require(set(pins)==set(PAIR) and d.check_seal()==seal,'freeze matrix')
    table(Y/'summary/calibration.csv',summary)
    cols=list(dict.fromkeys(k for r0 in riskrows for k in r0))
    table(Y/'summary/risk.csv',[{k:x.get(k) for k in cols} for x in riskrows])
    proof=write(Y/'checks/freeze.json',dict(status='FROZEN',**charge('freeze',clock),code=seal,preseal=PRE,
              inputs=assert_phase(io,'freeze'),rules=pins,env=env,validation_read_for_rule=False,
              format='NP inner file contains all folds. Scoring routine isolated by fold. No validation table or Kd scores in freeze.',
              files=list_info([Y/'checks/start.json',Y/'summary/calibration.csv',Y/'summary/risk.csv'])))
    marker(Y/'FROZEN',proof)
    write(U/'05_frozen.json',dict(status='PASS',at=now(),receipt=proof,n=16,code=seal,no_validation_metrics=True))
    print('FROZEN',proof,flush=True)
def locked(seal):
    lock=read(Y/'checks/freeze.json')
    require(sha(Y/'checks/freeze.json')==(Y/'FROZEN').read_text('ascii').strip()==read(U/'05_frozen.json')['receipt']
      and lock['status']=='FROZEN' and lock['code']==seal and set(lock['rules'])==set(PAIR),'all rules locked')
    pinned(lock['files'])
    for k,h in lock['rules'].items():require(sha(Y/'rules'/(k+'.json'))==h,'guard drift')
    return lock
def stage2_reference(meta):
    old=d.legacy('checks/B_frozen.json',meta)
    require(old['status']=='B_LOCKED' and not old['A_read'],'historical lock')
    for k,h in old['rule_hashes'].items():require(meta['rules/'+k]['sha256']==h,'B rule association')
    raw=d.old_rows('B_folds',meta)
    require(len(raw)==288 and meta['summary/B_folds.csv']['sha256']==old['files']['B_folds.csv']['sha256'],'B table')
    saved={(x['family'],x['profile'],int(x['fold']),x['method'],x['guard']):x
           for x in raw if x['guard'] in d.GUARDS}
    require(len(saved)==192,'inner B saved controls')
    return old,saved
def new_events(u,k,guard,scores):
    if guard['reject_all']:return np.zeros(len(u),bool),np.zeros(len(k),bool),0,0
    x,y=scores
    z1,z2=[r.offset_array(legacy.routes(q),guard['offsets'])for q in [u,k]]
    return x>=z1,k.eligible&(y>=z2),int((x==z1).sum()),int((k.eligible&(y==z2)).sum())
def historical_control(raw,calc,ref):
    for i,(method,guard) in enumerate(B[:-1]):
        s=ref[calc['family'],calc['profile'],calc['fold'],method,guard]
        require(raw['rows'][i]['u_hash']==s['u_bit_sha'] and raw['rows'][i]['k_hash']==s['k_bit_sha'],'baseline bits')
        for name in ('tp','fp','rank_fail','threshold_fail','n_k','n_u','fp_budget'):
            require(raw['rows'][i][name]==int(s[name]),'historical disagreement '+name)
def held_panel(meta,rule,model,u,k,key,lock,stored):
    p=rule['key']
    receipt=d.legacy('checks/'+key+'.json',meta)
    require(receipt['rule_sha']==rule['training_rule_pin'] and not receipt['uses_official'],'source rule')
    v_u=pn.held(u,rule['split'],receipt['held_U'])
    v_k=pn.held(k,rule['split'],receipt['held_K'])
    require(rule['train']==m.qsignature(m.part(u,rule['split']['fit'])) and
            rule['temp']==m.qsignature(m.part(u,[rule['split']['temp']])) and
            m.qsignature(m.part(k,rule['split']['fit']))==model['training']['source_K'],'roles')
    a0,b0=pn.old_masks(key,None,meta,lock,v_u,v_k)
    g=rule['guard']
    ur=m.residuals(model['training'],v_u);kr=m.residuals(model['training'],v_k)
    fa,tp,ties_u,ties_k=new_events(v_u,v_k,g,(ur['FBCC'],kr['FBCC']))
    eidx=B.index(('FBCC','empirical'))
    require(not (fa&~a0[eidx]).any() and not (tp&~b0[eidx]).any(),'looser than empirical')
    cell=dict(pre=p,u=v_u,k=v_k,fp=np.vstack([a0,fa]),tp=np.vstack([b0,tp]),
              guard=g,ur=ur,kr=kr)
    extras=[]
    for method,guard in B[:-1]:
        entry=stored[p['family'],p['profile'],p['fold'],method,guard]
        extras.append(dict(mode='inherited',effective=False,reject_all=entry['reject_all']=='True',
                   cal_n=int(entry['cal_n']),cal_fp=int(entry['cal_fp']),u_equal=int(entry['u_equal']),
                   k_equal=int(entry['k_eligible_equal'])))
    extras.append(dict(mode=g['mode'],effective=g['effective'],reject_all=g['reject_all'],
        cal_n=rule['temp']['n'],cal_fp=g['actual'],u_equal=ties_u,k_equal=ties_k))
    full,branch=pn.records(cell,B,extras)
    historical_control(cell,p,stored)
    return cell,full,branch
def matched_panel(cell):
    u,k=cell['u'],cell['k'];g=cell['guard']
    valid=not g['reject_all']
    def scores(q,res):
        a0=[res[j]for j in METHODS]
        if valid:
            a0.append(res['FBCC']-(r.offset_array(legacy.routes(q),g['offsets'])-g['empirical']))
        return a0
    ru=scores(u,cell['ur']);rk=scores(k,cell['kr'])
    nominal=len(u)//100
    n,cuts=a.common_boundaries(ru,nominal)
    fp=[values>=t for values,t in zip(ru,cuts,strict=True)]
    tp=[k.eligible&(values>=t) for values,t in zip(rk,cuts,strict=True)]
    require(all(v.sum()==n for v in fp),'different FP count')
    extra=[dict(common_fp=n,tie_gap=nominal-n,cut=t,eligible_A=True,reject_all=False,
          u_equal=int((x==t).sum()),k_equal=int((k.eligible&(y==t)).sum()))
          for x,y,t in zip(ru,rk,cuts,strict=True)]
    if not valid:
        fp.append(np.zeros(len(u),bool));tp.append(np.zeros(len(k),bool))
        extra.append(dict(common_fp=None,tie_gap=None,cut=None,eligible_A=False,reject_all=True,
                         u_equal=None,k_equal=None))
    panel=dict(pre=cell['pre'],u=u,k=k,fp=np.stack(fp),tp=np.stack(tp))
    full,branch=pn.records(panel,ORDER_A,extra)
    return panel,full,branch
def summaries(blocks,z,kind):
    panel={}
    for group in blocks.values():
        values=pn.summaries(group,B if kind=='B' else ORDER_A,z,kind)
        for key,val in values.items():panel.setdefault(key,[]).extend(val)
    return panel
def compare_previous(pooled,meta):
    prev={(x['family'],x['profile'],x['method'],x['guard']):x for x in d.old_rows('B_pooled',meta)}
    total=0
    for x in pooled:
        if x['guard']=='selective':continue
        q=prev[x['family'],x['profile'],x['method'],x['guard']]
        for t in ['n_u','n_k','fp','tp','rank_fail','threshold_fail','folds_met','fpir_low','fpir_high','tpir_low','tpir_high']:
            require(abs(float(x[t])-float(q[t]))<1.e-10,'historical pool '+t)
            total+=1
    require(total==528,'reference coverage')
    return total
def save_stage(panel,kind,decision=None):
    for name,records in panel.items():table(Y/'summary'/f'{kind}_{name}.csv',records)
    paths=list((Y/'summary').glob(f'{kind}_*.csv'))+list((Y/'private').glob(f'{kind}_*.npz'))
    if decision is not None:paths.append(Y/'checks/decision.json')
    return list_info(paths)
def validate(z,source,metadata,seal,env,io,clock):
    frozen=locked(seal)
    begin=write(Y/'checks/validation_entered.json',dict(at=now(),code=seal,freeze=sha(Y/'checks/freeze.json'),env=env))
    lock,stored=stage2_reference(metadata)
    groups={};tf=[];tb=[];progress=0;started=time.monotonic()
    for family in FAMS:
        for (pf,u),(kpf,k) in zip(pn.rotations(source,family,'fit'),pn.rotations(source,family,'Kd'),strict=True):
            require(pf==kpf,'profile crossing')
            frames=[]
            for sp in z['splits']:
                name=frozen_tag(family,pf,sp['check'])
                old=body(metadata,name)
                policy=read(Y/'rules'/(name+'.json'))
                require(policy['split']==sp and policy['key']==old['key'] and not policy['used_validation'],'frozen identity')
                cell,full,part=held_panel(metadata,policy,old,u,k,name,lock,stored)
                frames.append(cell);tf+=full;tb+=part
                export(Y/'private'/f'B_{name}.npz',**pn.pack(cell))
                progress+=1
            groups[family,pf]=frames
            dt=time.monotonic()-started
            log('B',progress,16,f'{family} {pf} decisions',s=round(dt,3),eta_s=round(dt*(16-progress)/progress,3))
    require(len(tf)==208 and len(tb)==832,'B matrix')
    decision=r.gate(tf)
    write(Y/'checks/decision.json',decision)
    result=dict(folds=tf,branches=tb,**summaries(groups,z,'B'))
    oldchecks=compare_previous(result['pooled'],metadata)
    files=save_stage(result,'B',decision)
    rec=write(Y/'checks/B_locked.json',dict(status='LOCKED',at=now(),entered=begin,
             initial_rule_set=sha(Y/'checks/freeze.json'),decision=decision,files=files,code=seal,
             prior_fields_matched=oldchecks,A_used=False,order=B))
    marker(Y/'B_LOCKED',rec)
    log('B locked',208,208,'All 192 inherited controls verified, primary gate locked before matched diagnostics.')
    matched={};best=[];split=[]
    for tag,cells in groups.items():
        batch=[]
        for cell in cells:
            mcell,full,parts=matched_panel(cell)
            batch.append(mcell);best+=full;split+=parts
            key=frozen_tag(*tag,cell['pre']['fold'])
            export(Y/'private'/f'A_{key}.npz',**pn.pack(mcell))
        matched[tag]=batch
    require(len(best)==112 and len(split)==448,'A coverage')
    alt=dict(folds=best,branches=split,**summaries(matched,z,'A'))
    afiles=save_stage(alt,'A')
    require(sha(Y/'checks/B_locked.json')==rec and d.check_seal()==seal,'B or code changed')
    proof=write(Y/'checks/evaluation.json',dict(status='COMPUTED',**charge('evaluation',clock),code=seal,
             B_receipt=rec,A_files=afiles,A_order=ORDER_A,env=env,access=assert_phase(io,'validate'),
             panel_rows={k:{name:len(v)for name,v in panel.items()} for k,panel in [('B',result),('A',alt)]}))
    marker(Y/'COMPUTED',proof)
    write(U/'06_computed.json',dict(at=now(),status='COMPUTED_PENDING_AUDIT',B=rec,receipt=proof))
    log('A',112,112,'Matched diagnostic complete. No rule promotion.',elapsed=round(time.monotonic()-clock,3))
    print('PRIMARY B',decision,flush=True)
def main():
    if len(sys.argv)==1:
        print('PLAN ONLY',d.ID,d.config()['primary']);return
    require(len(sys.argv)==3 and sys.argv[1] in ('freeze','validate','audit'),'phase and registered seal required')
    stage=sys.argv[1]
    if stage=='audit':from .audit import audit
    clock=time.monotonic()
    env=dict(exe=sys.executable,python=platform.python_version(),libraries={p:version(p)for p in
         ['numpy','torch','scipy','threadpoolctl']},cpu_only=True,threads=1,pid=os.getpid())
    with threadpool_limits(limits=1,user_api='blas'):
        io=d.IO(stage).install()
        z,source,meta=d.contract(stage,io)
        seal=d.check_seal()
        require(seal==sys.argv[2] and not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES']
             and env['libraries']==source['previous_versions'],'environment or execution seal')
        if stage=='freeze':freeze(z,source,meta,seal,env,io,clock)
        elif stage=='validate':validate(z,source,meta,seal,env,io,clock)
        else:audit(z,source,meta,seal,env,io,clock)
if __name__=='__main__':
    try:main()
    except Exception:d.fail('exec');raise
