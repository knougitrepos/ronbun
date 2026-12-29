"""Lineage and disjointness prior to any safety or held-out read."""
from . import common as x
from .common import c,f3,f5,H,R,S,T,V,J,L,N,U,Y,read,rows,sha,require,write,now,log,PRE,pin_dict
from research.btnet_reserve.preflight import verify_sources
from research.btnet_np import allocation as a
from research.btnet_frozen_dev import metrics as mt
import time

def upstream(z,env,check_stage5=False):
    f3.stage2(f3.settings())
    prior,proof=verify_sources(c.settings())
    legacy=read(S/'02_preflight.json')
    require(legacy['status']=='PASS' and all(v==legacy[k]for k,v in proof.items()),'legacy inputs')
    require(proof['local_academic_basis'] and proof['no_redistribution'] and not proof['institutional_clearance']
       and proof['lineage_unverified'] and proof['previous_versions']==env['libraries'],'permission or environment')
    roles=rows(S/'02_folds.csv')
    require(sha(S/'02_folds.csv')==legacy['split_sha256']==read(J/'02_provenance.json')['proof']['folds_pin'],'split')
    for name,nid in (('fit',124),('Kd',500)):
        rr=[r for r in roles if r['role']==name]
        require(sorted(int(r['fold'])for r in rr)==list(range(4)) and all(int(r['ids'])==nid for r in rr)
            and [nid*4,sum(int(r['n'])for r in rr)]==z['roles']['inner_'+name],'identity contract')
    if check_stage5:
        require(sha(L/'run_manifest.json')==(L/'COMPLETED').read_text('ascii').strip()==z['stage5_pin'],'previous inner lock')
        five=read(L/'run_manifest.json')
        require(five['status']=='completed' and five['decision']==read(J/'09_final.json')['decision'] and
                not any(five[k]for k in ('uses_reserved_validation','uses_official_test','uses_development_safety')),'inner scope')
        require(sha(V/'run_manifest.json')==(V/'COMPLETED').read_text('ascii').strip()==z['stage3_pin'],'old holdout manifest digest')
    p=f3.Prior(prior)
    pre=p.receipt('preflight',None)
    inner=p.receipt('inner',p.step_hash('preflight'))
    sel=p.receipt('selection',p.step_hash('inner'))
    r=sel['result']
    require(r['training_ids']==dict(fit=496,Kd=2000) and not any(r[k] for k in
        ('safety_used','heldout_used','official_used')),'basis exposure')
    selected=p.json('rules/selected.json',sel)
    require(r['selected']==p.used['rules/selected.json']['sha256'],'selected basis')
    basis={a.key(f,pf,1):mt.base(selected[a.key(f,pf,1)])for f,pf in x.PAIRS}
    pins={name:pin_dict(v) for name,v in basis.items()}
    require(len(pins)==4 and proof['prior_population_audit']['official_queries']==0,'scope')
    proof.update(approval_scope='Stage 6 only, local reuse of existing development scores. No official test or redistribution.',
         fixed_inner_ids=r['training_ids'],fixed_bases=pins,selection_sha=p.step_hash('selection'),
         previous_selected=r['selected'],pre_artifacts=pre['artifacts'],input_key_digest=pin_dict(p.used),
         role_pin=legacy['split_sha256'],role_rows=roles,stage2_sha=z['stage2'],stage3_manifest_digest_only=z['stage3_pin'],
         stage5_sha=z['stage5_pin'],stage5_pre=f5.PRE,stage5_code=f5.check_seal(),stage3_code=f3.code_check())
    return proof,basis
def preflight(z,env,io,then):
    require(not Y.exists(),'new run only')
    proof,_=upstream(z,env,True)
    log('preflight',1,1,'Scope, source history, role membership digests, 4 frozen inner bases verified. No safety or validation arrays.')
    h=write(U/'02_provenance.json',dict(status='PASS',at=now(),elapsed_s=time.monotonic()-then,proof=proof,io=io.record(),
        preseal=PRE,env=env,safety_opened=False,held_opened=False,previous_results_opened=False,previous_stage3_manifest='digest only'))
    print('PREFLIGHT',h,flush=True)
def main():
    from .common import Access,cfg_check,env
    then=time.monotonic()
    e=env()
    ac=Access('preflight').install()
    try:preflight(cfg_check(),e,ac,then)
    except Exception:x.exception('preflight');raise
if __name__=='__main__':main()
