"""Cross-apply two historical half-fit bases, then freeze one final guard per block."""
from . import common as x
from .common import (Y,U,S,T,V,J,N,R,c,f3,f5,FAMS,PFS,PAIRS,METHODS,ROUTES,PRE,read,write,sha,now,require,log,
                     pin_dict,table,listing,unique_write,info)
from .policy import transfer_leg,choose,verify_select,feature_signature
from .provenance import upstream
from research.btnet_selective import panels,rule
from research.btnet_reserve import methods
from research.btnet_frozen_dev import metrics as mt,ledger as lg
from research.btnet_np import allocation as a,guard as g
import time,numpy as np

def inner(z,env,io,seal,then):
    require(not Y.exists(),'new path required')
    pr,bases=upstream(z,env)
    require(pr==read(U/'02_provenance.json')['proof'],'preflight drift')
    Y.mkdir(exist_ok=False)
    for k in ('rules','checks','private','summary','provenance'):(Y/k).mkdir()
    write(Y/'checks/start.json',dict(run_id=x.ID,at=now(),env=env,preseal=PRE,settings=z,code=seal))
    write(Y/'provenance/lineage.json',pr)
    log('inner',0,4,'Only previous inner U scores and two saved directions. No safety or held-out scores.',pid=env['pid'])
    meta=read(R/'run_manifest.json')['files']
    derived={};summary=[];raw=[];seen=set()
    for fam in FAMS:
        for pf,u in panels.rotations(pr,fam,'fit'):
            tag=a.key(fam,pf,1)
            require(len(u)==21533 and len(np.unique(u.identity))==496,'inner fit')
            packs={};legs=[];usable=True
            for i,sp in enumerate(z['risk_halves']):
                src=methods.part(u,sp['folds'])
                dst=methods.part(u,z['risk_halves'][1-i]['folds'])
                v=sp['stage2_original_check']
                rel=f'rules/{fam}_{pf}_v{v}.json'
                require(rel in x.SOURCES and rel not in seen,'one basis per leg')
                old=f5.legacy(rel,meta); seen.add(rel)
                fit=old['training']
                require(old['key']==dict(family=fam,profile=pf,fold=v) and old['split']['fit']==sp['folds']
                       and fit['source_U']==methods.qsignature(src) and len(np.unique(src.identity))==248
                       and fit['source_K']['folds']==sp['folds'] and fit['source_K']['ids']==1000,'training provenance')
                usable=usable and methods.enough(src,z)
                leg,arr=transfer_leg(src,dst,fit['shapes']['FBCC'])
                leg.update(src=sp['folds'],dst=z['risk_halves'][1-i]['folds'],source_path=rel,source_pin=meta[rel]['sha256'])
                legs.append(leg)
                packs.update({f'l{i}_{k}':v for k,v in arr.items()})
                summary.append(dict(family=fam,profile=pf,source='+'.join(map(str,leg['src'])),destination='+'.join(map(str,leg['dst'])),
                   src_n=len(src),dst_n=len(dst),src_ids=leg['source']['ids'],dst_ids=leg['destination']['ids'],
                   src_fp=leg['source_fp'],dst_fp=leg['destination_fp'],cut=leg['offset'],basis=leg['basis_pin']))
            require(sum(l['destination']['n']for l in legs)==len(u) and legs[0]['source']==legs[1]['destination'] and
                  legs[0]['destination']==legs[1]['source'],'cross-fit coverage')
            derived[tag]=dict(directions=legs,usable=usable,base=bases[tag],basis_sha=pin_dict(bases[tag]))
            path=Y/'private'/('inner_'+tag+'.npz')
            unique_write(path,**packs);raw.append(path)
            log('inner',len(derived),4,f'{tag} both legs verified')
    require(seen==x.SOURCES,'old rule coverage')
    table(Y/'summary/directions.csv',summary)
    p=Y/'rules/inner.json'
    write(p,dict(blocks=derived,code=seal,preseal=PRE,source=pr['previous_selected'],safety_scores=False,held_out=False))
    require(x.code_check()==seal,'code or test drift')
    paths=[Y/'checks/start.json',Y/'provenance/lineage.json',Y/'summary/directions.csv',p,*raw]
    h=x.receipt('inner',dict(preseal=PRE,code=seal,env=env,files=listing(paths),source_rules=len(seen),access=io.record(),
          legs=len(summary),calibration=False,held=False,elapsed_s=time.monotonic()-then),'INNER_LOCKED','05_inner.json')
    print('INNER_LOCKED',h)
def frozen_reference():
    gate=read(T/'04_frozen.json')
    freeze=read(V/'checks/freeze.json')
    require(sha(V/'checks/freeze.json')==gate['receipt']==(V/'FROZEN').read_text('ascii').strip()
            and freeze['code']==f3.code_check() and freeze['status']=='PASS' and not freeze['held_opened']
            and gate['held_inputs']==0 and gate['status']=='PASS','previous freeze')
    p=V/'rules/frozen.json'
    require(sha(p)==gate['frozen']==freeze['rule_sha256'] and freeze['n_rules']==48,'previous rule set')
    rules=read(p)
    require(rules['parameters']==f3.settings() and rules['real_validation_seen_in_this_run']is False,'previous prevalidation lock')
    return rules,gate
def safety(z,env,io,seal,then):
    r,prev=x.load_receipt('inner','INNER_LOCKED','05_inner.json',seal)
    require(not (Y/'checks/safety.entered.json').exists() and not (Y/'checks/validation.entered.json').exists(),'single pass safety')
    proof=read(Y/'provenance/lineage.json')
    inner=read(Y/'rules/inner.json')['blocks']
    require(env['libraries']==proof['previous_versions'] and len(inner)==4 and r['legs']==8,'source')
    entered=Y/'checks/safety.entered.json'
    write(entered,dict(at=now(),code=seal,inner=prev,once=True))
    p=f3.Prior(c.selected_pins())
    step=p.receipt('safety',proof['selection_sha'])
    frozen=p.receipt('freeze',p.step_hash('safety'))
    orig=p.json('rules/frozen.json',frozen)
    require(not frozen['result']['official_used'] and not frozen['result']['heldout_used']
      and frozen['result']['frozen']==p.used['rules/frozen.json']['sha256'],'historical reference')
    rosters,summary,_=lg.ledger(p,z,'safety',dict(artifacts=proof['pre_artifacts']))
    v=lg.queries(p,'safety',rosters,step)
    boot=z['bootstrap']
    size=len(rosters['safety']['index'])
    draws=g.draws(rosters['safety']['identity'],boot['replicates'],boot['safety_seed'])
    ic=g.iid_cap(size,1)
    require(ic==91 and size==10929 and draws[1].shape==(2000,320),'safety layout')
    log('safety',0,4,'Final safety only. Cross-fitted sources already sealed.',n=size)
    sets={};riskrows=[];controls=[];selected=[];files=[entered]
    for j,(fam,pf)in enumerate(PAIRS):
        tag=a.key(fam,pf,1);entry=inner[tag];base=entry['base']
        require(pin_dict(base)==proof['fixed_bases'][tag],'basis pin')
        u=v[fam,pf,'safety']
        values=mt.residuals(base,u)
        opts={};hashes={}
        for name in METHODS:
            opts[name],diagnostic=mt.safety_one(values[name],draws,ic,orig[tag][name])
            hashes[name]={}
            for guard in f3.GUARDS:
                opt=opts[name][guard]
                hashes[name][guard]=mt.rule_hash(tag,base,name,guard,opt)
                controls.append(dict(family=fam,profile=pf,method=name,guard=guard,rule_pin=hashes[name][guard],**opt,**diagnostic[guard]))
        E,C=[opts['FBCC'][a0]['offset']for a0 in f3.GUARDS]
        high,choice=choose(entry['directions'],u,values['FBCC'],E,C,draws,z,entry['usable'])
        validation=verify_select(u,values['FBCC'],high,choice,draws)
        ref=dict(base=base,guards=opts,hashes=hashes)
        key=feature_signature(ref,choice)
        sets[tag]=dict(**ref,risk=high,candidate=choice,candidate_sha=key,check=validation)
        selected.append(dict(family=fam,profile=pf,mode=choice['mode'],effective=choice['effective'],
          reject_all=choice['reject_all'],risk=','.join(map(str,high['high'])) if high else '',
          insufficient=','.join(map(str,high['unsupported'])) if high else '',safety_n=size,
          nominal_fp=size//100,empirical_fp=opts['FBCC']['empirical']['fp'],cluster_fp=opts['FBCC']['cluster95']['fp'],
          selective_fp=choice['actual'],passes=choice['draw_pass'],E=E,Cg=C,at_cut=choice.get('cal_at_cut'),
          **{f'd{b}':choice['offsets'][str(b)] if choice['offsets'] else None for b in ROUTES},pin=key))
        for b in (high['rows'] if high else [dict(branch=br,group='insufficient')for br in ROUTES]):
            riskrows.append(dict(family=fam,profile=pf,**b))
        fn=Y/'private'/('safety_'+tag+'.npz')
        br=rosters['safety']['branch']
        masks=np.stack([values[m]>=opts[m][g0]['offset']for m,g0 in x.B[:-1]]+
              [np.zeros(size,bool)if choice['reject_all']else values['FBCC']>=rule.offset_array(br,choice['offsets'])])
        unique_write(fn,residual=np.stack([values[m]for m in METHODS]),cluster=draws[0].astype(np.uint16),branch=br.astype(np.uint8),
                     accepted=np.packbits(masks,axis=1,bitorder='little'));files.append(fn)
        log('safety',j+1,4,tag+' guard verified',seconds=round(time.monotonic()-then,3))
    # Only now compare all 48 unchanged control parameter sets with the original Stage 3 safety seal.
    hist,gate=frozen_reference()
    require(hist['basis_sha']==proof['previous_selected'] and hist['offset_source']==frozen['result']['frozen'] and
        hist['safety_pins']=={k:v for k,v in p.used.items() if k in f3.SCORES['safety']},'predecessor safety')
    for tag,entry in sets.items():
        require(hist['blocks'][tag]=={k:entry[k]for k in ('base','guards','hashes')},'Stage 3 drift')
    require(len(controls)==48 and len(riskrows)==16 and len(selected)==4,'frozen cardinalities')
    keys=list(dict.fromkeys(c0 for row in riskrows for c0 in row))
    for name,data in [('risk',[{k:r.get(k)for k in keys}for r in riskrows]),('safety_controls',controls),('safety_selective',selected)]:
        fn=Y/'summary'/(name+'.csv');table(fn,data);files.append(fn)
    path=Y/'rules/frozen.json';files.append(path)
    h=write(path,dict(blocks=sets,preseal=PRE,code=seal,inner=prev,previous_48=gate['frozen'],unchanged=48,added=4,
               family_order=PAIRS,order_B=x.B,order_A=x.A,settings=z,safety_membership=summary[0],seen_holdout_this_run=False))
    require(x.code_check()==seal,'code changed')
    key=x.receipt('freeze',dict(preseal=PRE,code=seal,env=env,files=listing(files),n_rules=52,historical_offsets_verified=48,
            rule_pin=h,inner=prev,source_files=p.used,access=io.record(),held_opened=False,
            elapsed_s=time.monotonic()-then),'FROZEN','05_frozen.json')
    print('FROZEN',key,'RULES',h,flush=True)
def check_lock(z,seal):
    inner,prev=x.load_receipt('inner','INNER_LOCKED','05_inner.json',seal)
    obj,pin=x.load_receipt('freeze','FROZEN','05_frozen.json',seal)
    path=Y/'rules/frozen.json'
    pack=read(path)
    require(obj['inner']==prev==pack['inner'] and sha(path)==obj['rule_pin'] and pack['settings']==z and pack['code']==seal and
        pack['preseal']==PRE and not pack['seen_holdout_this_run'] and obj['n_rules']==52 and obj['historical_offsets_verified']==48,'lock')
    for fam,pf in PAIRS:
        tag=a.key(fam,pf,1);q=pack['blocks'][tag]
        for name,g0 in x.B[:-1]:
            require(mt.rule_hash(tag,q['base'],name,g0,q['guards'][name][g0])==q['hashes'][name][g0],'control hash')
        require(feature_signature(q,q['candidate'])==q['candidate_sha'],'candidate hash')
    return pack,pin
