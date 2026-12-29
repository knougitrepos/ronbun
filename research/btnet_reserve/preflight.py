"""Validate prior evidence and inner files, never read any full roster."""
import sys, time, traceback
import numpy as np
from . import common as c

FEATURES={'index':'int32','source':'int32','identity':'int32','branch':'int32','group':'int8',
          'log2_res':'float64','fold':'int8','fiqa_score':'float64','raw_norm':'float64'}
SEARCH={'score':'float32','rank':'int16','index':'int32'}
def verify_sources(cfg):
    m=c.selected_pins()
    work=c.read(c.PRIOR/'07_final.json')
    c.require(work['complete'] and work['manifest']==c.NP_MANIFEST and not work['official'],'prior receipt')
    for rel in c.META-{'run_manifest.json','COMPLETED'}:
        c.require(c.sha(c.N/rel)==m['files'][rel]['sha256'],'prior metadata '+rel)
    pre=c.read(c.N/'checks/preflight.json')
    inner=c.read(c.N/'checks/inner.json')
    original=c.read(c.N/'checks/parameters.json')
    pins=c.read(c.N/'checks/source_hashes.json')
    c.require(pre['status']==inner['status']=='PASS' and inner['previous']==c.sha(c.N/'checks/preflight.json'),'stage chain')
    c.require(c.sha(c.PRIOR/'01_protocol.md')==pre['protocol']==inner['protocol'],'legacy protocol')
    cp=c.HOME/'configs/experiments/btnet_np_dev_v1.json'
    c.require(original==c.read(cp) and pre['config']==c.sha(cp)==inner['config'],'legacy settings')
    c.require(pre['result']['same_image_in_multiple_roles']==0 and pre['result']['shared_identity_roles']==['Gd','Kd']
        and pre['result']['ids']==5315 and pre['result']['assignment']=='fixed before scores'
        and not pre['result']['fr_unseen_verified'] and not pre['result']['official_queries'],'prior ID and byte audit')
    c.require(inner['result']['rows']=={'Kd':41982,'fit':21533} and inner['result']['scope']=='inner'
            and not inner['result']['torch_cuda_initialized'],'inner')
    c.require(original['split']['gallery']==cfg['gallery_ids']==3000 and original['split']['folds']==4,'gallery')
    c.require(original['training']['shrinkage']==cfg['np_grid'] and original['bootstrap']['replicates']==cfg['replicates'],'baseline parameters')
    basis=c.HOME/'publish/support/survface_btnet_campaign_20261225_v1/00_gate0_authority_academic_basis.json'
    c.require(c.sha(basis)==original['source']['authority_record']==pins[str(basis)],'basis pin')
    auth=c.read(basis)
    c.require(auth['academic_distribution_basis_confirmed'] and auth['researcher_override_approved']
        and auth['real_face_authority_confirmed'] is False and auth['local_security_and_retention_scope']['redistribution_forbidden']
        and auth['local_security_and_retention_scope']['external_sharing_forbidden'],'scope of use')
    c.require(str(c.BASE) in auth['local_security_and_retention_scope']['storage_roots'],'retention location')
    for nm,pin in m['code'].items():
        c.require(c.sha(c.HOME/'research/btnet_np'/nm)==pin,'NP code drift '+nm)
    for nm,pin in original['source']['code'].items():
        c.require(c.sha(c.HOME/nm)==pin==pins[str(c.HOME/nm)],'frozen basis '+nm)
    provenance={k:v for k,v in pins.items() if k.endswith(('PQ64_centroids.npy','PQ64_gd_codes.npy','Gd_raw.npy'))}
    c.require(len(provenance)==6,'P and Gd pins')
    for model in cfg['models']:
        c.require(sum(f'\\{model}\\PQ64_' in x for x in provenance)==2,'P model pins')
    digests={f"private/inner_{r['family']}_{r['role']}_{r['profile']}.npz":r['digest']
             for r in c.rows(c.N/'checks/inner_retrieval.csv') if r['scope']=='inner' and r['profile'] in cfg['profiles']}
    c.require(len(digests)==8,'score file coverage')
    for rel in c.INPUTS:
        pin=m['files'][rel]['sha256']
        c.require(pin==inner['artifacts'][rel] and (rel.endswith('_features.npz') or digests[rel]==pin),'score chain')
    return m,dict(prior=c.N.name,prior_sha256=c.NP_MANIFEST,inner_sha256=c.sha(c.N/'checks/inner.json'),
        source_inventory_sha256=c.sha(c.N/'checks/source_hashes.json'),prior_population_audit=pre['result'],
        prior_settings=pre['config'],preflight=inner['previous'],original_split=original['split'],
        prior_code=m['code'],dependent_code=original['source']['code'],previous_versions=pre['packages'],
        P_PQ64_and_Gd_fingerprints_inherited=provenance,original_artifacts_reread=False,
        authority_record=str(basis),authority_sha256=c.sha(basis),local_academic_basis=True,
        institutional_clearance=False,ethics=auth['institutional_irb_determination'],
        lineage_unverified=auth['duke_ms1m_lineage_unverified'],no_redistribution=True,
        approval_scope='Stage 2, saved development inner only. No permission for new face processing or external release.',
        inputs={q:m['files'][q] for q in sorted(c.INPUTS)})
def schema(arr,spec,size):
    c.require(set(arr)==set(spec),'unexpected fields')
    for name,typ in spec.items():
        x=arr[name]
        c.require(x.shape==(size,) and x.dtype==np.dtype(typ) and np.isfinite(x).all(),'shape or type '+name)
def validate_features(x,role,config):
    expect=config['roles'][role]
    schema(x,FEATURES,expect['n'])
    side=np.exp2(x['log2_res'])
    c.require(np.isfinite(side).all() and np.allclose(side,side.round(),atol=1e-8,rtol=0) and (side>=1).all(),'long side')
    side=side.round().astype(np.int64)
    br=np.select([side<=7,side<=14,side<=28],[7,14,28],112)
    c.require(np.array_equal(x['branch'],br) and np.array_equal(x['group'],np.select([br<=14,br==28],[0,1],2)),'route')
    c.require(np.all(x['raw_norm']>0) and (x['identity']>=0).all() and (x['identity']<(744 if role=='fit' else 3000)).all(),'quality or ID')
    for key,limit in [('index',33754 if role=='fit' else 62545),('source',220888)]:
        idx=x[key]
        c.require((np.diff(idx)>0).all() and 0<=idx[0]<=idx[-1]<limit,'internal order')
    ids=np.unique(x['identity'])
    c.require(len(ids)==expect['ids'] and set(x['fold'])==set(range(4)),'fold universe')
    out=[]
    for f in range(4):
        mask=x['fold']==f
        uid,mult=np.unique(x['identity'][mask],return_counts=True)
        c.require(len(uid)==expect['ids_per_fold'] and not np.isin(uid,x['identity'][~mask]).any(),'identity crossover')
        out.append(dict(role=role,fold=f,n=int(mask.sum()),ids=len(uid),largest_group=int(mult.max()),
            fp_budget_if_nonmated=int(mask.sum()//100) if role=='fit' else '',
            **{f'b{r}':int((br[mask]==r).sum()) for r in (7,14,28,112)},
            identity_positions_sha256=c.digest(uid.tobytes()),source_sequence_sha256=c.digest(x['source'][mask].tobytes())))
    return out
def validate_all(cfg,meta):
    slices=[];ref={}
    for fam in cfg['models']:
        for role in ('Kd','fit'):
            x=c.load_npz(fam,role,'features',meta)
            part=validate_features(x,role,cfg)
            if role not in ref:
                slices.extend(part);ref[role]=x
            else:
                for name in FEATURES.keys()-{'raw_norm'}:
                    c.require(np.array_equal(ref[role][name],x[name]),'cross-model pairing '+name)
            for profile in cfg['profiles']:
                s=c.load_npz(fam,role,profile,meta)
                schema(s,SEARCH,len(x['index']))
                c.require(np.array_equal(x['index'],s['index']),'score order')
                c.require(np.all((s['rank']>=1)&(s['rank']<=3000)) if role=='Kd' else not s['rank'].any(),'rank')
                if profile=='Origin':c.require((np.abs(s['score'])<=1.00001).all(),'cosine')
                else:c.require((s['score']<=0).all(),'ADC')
    c.require(not np.intersect1d(ref['fit']['source'],ref['Kd']['source']).size,'source overlap')
    return slices
def main():
    c.bootstrap_runtime()
    ac=c.Access().install()
    then=time.monotonic()
    cfg=c.settings()
    m,receipt=verify_sources(cfg)
    slices=validate_all(cfg,m['files'])
    c.require(ac.reads==c.META|c.INPUTS and not ac.denied,'I/O coverage')
    c.table(c.SUP/'02_folds.csv',slices)
    c.write(c.SUP/'02_preflight.json',dict(status='PASS',at=c.now(),elapsed_s=time.monotonic()-then,
        split_sha256=c.sha(c.SUP/'02_folds.csv'),preseal=c.PRESEAL,io=ac.record(),**receipt))
    c.log('preflight',12,12,'Inner file pins, 8 role/fold blocks, permissions and code provenance verified.')
    for q in slices:print(q['role'],q['fold'],q['ids'],q['n'],q['largest_group'],q['b7'],q['fp_budget_if_nonmated'])
if __name__=='__main__':
    try: main()
    except Exception:
        c.write(c.SUP/('preflight_error_'+str(time.time_ns())+'.json'),dict(at=c.now(),status='HOLD',exception=traceback.format_exc()))
        raise
