"""Evidence chains. SHA streaming only for historical payloads. No deserialization of weights."""
from .common import (U,H,Y,S,S1,S4,STAGES,W,N,G,G2,G3,G4,EMB,D,ARCH,C,Q,PRE,KEYS,FAMS,PFS,
    METHODS,GUARDS,SELECT,Path,verify,require,sha,read,write,info,now,env,table,config,log,digest)
import math,time
PINS={
 N:'22997cb39275cd96187abb8d1d1edffed216acc430e4996db193155f41ada60b',
 S1:'34e6cb9c523cf5cc44121a23c3812959c552013d2d0fe0f4f43091474dcd0969',
 STAGES[2]:'42e435188acc0debe170cc875d73c40304ece27f7f5ad927c0240c362a810632',
 STAGES[3]:'3a7b7f7ab2e02451a9b58a116cc2a30d9cb853fa81e2e8debba6321ac51447ab',
 STAGES[5]:'3fa0e7ff54ebfa98c3b3063abe039f7e95a2551bee9b9cabedd52572cd6601c7',
 W:'fecd59269ae76f22d8f5969202a337ce435de033459b8e6d7a6d3e490439360c',
 D:'1807e5ef7f7966169477583c9f02445679c19b668300acb5eebf6ac171a247a1',
 G2:'a43ade417540453b7e2c3526f17396f2f565b0f4c81dbbb4a73f409f4841014b',
 G3/'btnet_g3a_ft_a0_20261225_v1':'75a417d9913ad953dbde89bbc996ce21fb67558d2328bdf51226b51ec77d8294',
 G3/'btnet_g3b_parent_a0_20261225_v1':'014c134d3d5e562e38ccde8a97350ea943dd0b4d686f4031704670f187065f23'}
AR={'btnet_origin_reproduced_g3_g4_20261225_v1':'2afd901ddd4ced12e6fe07b4eb47a8ffa43a809d0dead6dee27bf6c75f6268b5',
    'btnet_g5_g7_pq_fbcc_baseline_20261226_v1':'fadddfe7d3ec6d65b2a0a8fcad563e3bd2bcfa538d696c8a11bfdf382ec39dcd',
    'btnet_nested_d_and_errata_20261226_v1':'03c74fbdd6a9377b476268319a28dab4d19a8d15060eda9f95fb6d378d70e253'}
def coverage(a,b,s):
    require(set(a)==set(b)==set(KEYS)and set(s['blocks'])==SELECT,'required blocks')
    cov=[];common=0
    for key in KEYS:
        r=a[key];z=b[key]
        require(set(METHODS)<=set(z)and set(r['shape'])==set(METHODS[:5])and r['shrink']['C']in (0,.25,.5,.75,1)
            and all(len(x)==3 and all(map(math.isfinite,x)) for x in [r['plan']['C']['shift'],
            r['plan']['Global-safe']['shift'],r['plan']['Global-safe']['equal']]),'basis '+key)
        for name in METHODS:
            e,c=[z[name][g]['offset'] for g in GUARDS]
            require(0<=e<=c and math.isfinite(c),'guard coverage '+key+name)
        group='N/A: no stage6 rule'
        if key in SELECT:
            blk=s['blocks'][key]
            require(blk['base']==dict(shape=r['shape'],shrink=r['shrink']['C'],shift=r['plan']['C']['shift']),'S6 shape')
            for m in METHODS[:6]:
                for g in GUARDS:
                    require(blk['guards'][m][g]==z[m][g],'S6 guard '+key+m+g)
                    common+=1
            opt=blk['candidate']
            require(opt['mode']=='selective' and opt['effective']and not opt['reject_all']and
               set(opt['offsets'])=={'7','14','28','112'} and opt['empirical']==z['FBCC']['empirical']['offset'] and
               opt['cluster95']==z['FBCC']['cluster95']['offset'] and
               all(math.isfinite(v)and v>=opt['empirical']for v in opt['offsets'].values()),'candidate')
            group=blk['candidate_sha']
        f,p,t=key.split('_')
        cov.append(dict(family=f,profile=p,target_pct=int(t),basis='NP inner 496 + Kd inner 2000',
            guard='NP safety 320',score='cosine' if p=='Origin'else 'negative_squared_l2_adc',np_c_shrink=r['shrink']['C'],
            B=16+int(key in SELECT),A=8+int(key in SELECT),selective=group,selected_hash=digest(r),guard_hash=digest(z)))
    require(common==48 and sum(x['B'] for x in cov)==516 and sum(x['A']for x in cov)==260,'coverage')
    return cov

def preflight():
    t=time.perf_counter();z=config();environment=env()
    require(not Y.exists()and not (U/'02_lineage.json').exists(),'exclusive')
    active={};refs={};archives={};roots={};verified={}
    def pin(p,h,reason,sz=None,use=True):
        key=p.as_posix()
        if key not in verified:
            require(p.is_file()and not p.is_symlink(),'missing '+key)
            verified[key]=info(p)
        v=verified[key]
        require(v['sha256']==h and (sz is None or v['bytes']==sz),'source drift '+key)
        if use:
            active[key]=v;refs.setdefault(key,[]).append(reason)
    for folder,key in PINS.items():
        q=folder/'run_manifest.json';pin(q,key,'sealed root')
        m=read(q)
        require(m['status']=='completed'and (folder/'COMPLETED').read_text('ascii').strip()==key,'completion '+folder.name)
        roots[folder.name]=dict(pin=key,completed=True)
        if folder in (S1,N,*STAGES.values()):
            files=m['files']
            if isinstance(files,list):files={e['path']:e for e in files}
            for k,r in files.items():
                require((folder/k).resolve().is_relative_to(folder),'inventory location')
                pin(folder/k,r['sha256'],folder.name,r['bytes'],k in ('rules/frozen.json','rules/selected.json','checks/source_hashes.json','02_sources.json'))
            roots[folder.name].update(file_count=len(files))
    require(read(S1/'13_final.json')['status']=='PASS'and
       read(S1/'13_final.json')['sources_sha256']==sha(S1/'02_sources.json'),'S1')
    for i,p in STAGES.items():
        fp=S/p.name/'09_final.json';r=read(fp)
        require(r['status']=='PASS' and r.get('run_manifest_sha256',r.get('manifest_sha256'))==PINS[p],'stage '+str(i))
        roots[p.name]['receipt']=sha(fp)
        if i==6:
            require(sha(fp)==read(U/'00_start.json')['previous_receipt'] and r['decision']['result']=='TRANSFER_SUPPORTED','last result')
            pin(S/p.name/'support_manifest.json',r['support_manifest_sha256'],'stage6 info')
    four=read(S4/'09_final.json')
    require(four['status']=='PASS' and four['source_stage3']==PINS[STAGES[3]] and
      sha(S4/'manifest.json')==four['manifest_sha256']== '8141454dd9af9abd02f519f75bc702849cf9d7e7e376c8fdd47479bca00402b8','S4')
    m=read(S4/'manifest.json');verify(S4,m['files'])
    require(m['status']=='completed' and sha(Path(four['report']))==four['report_sha256'],'S4 docs')
    roots[S4.name]=dict(pin=four['manifest_sha256'],completed=True,receipt=sha(S4/'09_final.json'),file_count=len(m['files']))
    log('provenance',1,4,'NP, 1-6 and upstream manifest chain verified')
    source_map={}
    for label,key in AR.items():
        q=ARCH/label/'COPY_MANIFEST.json';pin(q,key,'archive root')
        a=read(q)
        require(len(a['files'])==a['file_count'] and ('PASS'in a['status']),'archive state')
        for row in a['files']:
            orig=Path(row['source']);target=q.parent/row['relative']
            require(target.resolve().is_relative_to(q.parent),'archive containment')
            pin(target,row['sha256'],'archive copy',row['bytes'],False)
            source_map.setdefault(orig,[]).append(row)
        archives[label]=dict(sha256=key,files=len(a['files']),size=int(a['total_bytes']),copied_hashes_verified=True)
    def historical(p):
        require(p in source_map,'archived source needed '+p.name)
        for r in source_map[p]:pin(p,r['sha256'],'archive match',r['bytes'])
    old=read(S1/'02_sources.json')
    for r in old['pins']:pin(Path(r['path']),r['sha256'],'stage1 sources',r['bytes'],False)
    log('provenance',2,4,'G3/G4, G5-G7 and nested D archive bytes verified')
    n=read(N/'run_manifest.json')
    require(not n['official_test']and n['checks']['independent_count_replay']and n['checks']['safety_checks']==1344,'NP')
    for k,h in n['code'].items():pin(H/'research/btnet_np'/k,h,'NP source')
    sel=read(N/'checks/selection.json')['result'];fr=read(N/'checks/freeze.json')['result']
    require(sel['blocks']==32 and sel['training_ids']=={'Kd':2000,'fit':496} and not any(sel[k]for k in ('heldout_used','official_used','safety_used'))
       and fr['rule_count']==1344 and (fr['n'],fr['ids'])==(10929,320) and not fr['heldout_used'] and not fr['official_used']
       and fr['frozen']==sha(N/'rules/frozen.json')and sel['selected']==sha(N/'rules/selected.json'),'training provenance')
    auth=read(C/'00_gate0_authority_academic_basis.json')
    npins={Path(k):h for k,h in read(N/'checks/source_hashes.json').items()}
    for f in [C/'00_gate0_authority_academic_basis.json',Q/'quality.npy',Q/'image_hashes.jsonl',Q/'population.csv',
              Q/'manifest.json',H/'research/btnet_campaign/nested_calibration_v2.py',H/'research/btnet_campaign/calibration_pq.py',
              H/'research/btnet_campaign/stage5_7_pq_fbcc.py',G2/'run_manifest.json',D/'run_manifest.json']:
        pin(f,npins[f],'NP inherited')
    require(auth['academic_distribution_basis_confirmed'] and not auth['real_face_authority_confirmed']
        and auth['local_security_and_retention_scope']['external_sharing_forbidden'],'academic scope')
    g2=read(G2/'run_manifest.json')['files']
    for name in ('official/G.csv','official/K.csv','official/U.csv','summary/roles.csv','summary/branch_counts.csv'):
        pin(G2/name,g2[name]['sha256'],'official ledger',g2[name]['size'])
    for p in [G4/'g4_crossval_summary.json',C/'02b_gate2_g3a_grid_recheck_resolution.json',
        C/'02_gate2_g3a_ft_result.json',C/'03_gate3_g3b_parent_result.json',C/'04_g4_crossval_receipt.json',
        C/'05_g5_g7_receipt.json',D/'run_manifest.json',D/'summary/protocol_b_full_320.csv']:
        historical(p)
    require(read(G4/'g4_crossval_summary.json')['status']=='PASS'and read(C/'05_g5_g7_receipt.json')['status']=='PASS'
       and read(C/'02b_gate2_g3a_grid_recheck_resolution.json')['resolved_gate_state']=='DISPLAY_MATCH_AFTER_GRID_RECHECK','campaign')
    d=read(D/'run_manifest.json')
    require(d['input_lineage']['g2_manifest_sha256']==PINS[G2] and
        d['input_lineage']['fiqa_quality_sha256']==npins[Q/'quality.npy'],'same ledger/quality')
    extraction={}
    for f in FAMS:
        p=EMB[f]/'extraction_manifest.json';historical(p);e=read(p)
        require(e['status']=='PASS'and e['family']==f and e['target']=='official' and
          e['role_counts']=={'K':60423,'G':60294,'U':121736} and set(e['branches'])=={'112','28','14','7'}
          and all(x['status']=='PASS' for x in e['branches'].values()) and
          e['zip_sha256']=='2fbb0876bc4761217c6de5576905e2524b8ca50ad7905720a5b4b378a0ff8e13','G3')
        pin(C/e['peer_file'],e['peer_sha256'],'family peer')
        extraction[f]=dict(official_zip=e['zip_sha256'],source=EMB[f].name,manifest=sha(p),peer=e['peer_sha256'],branches=list(e['branches']))
        for role in ('K','U','G'):
            for suffix in ('branch','branch_order' if role=='G'else 'raw_norm'):
                name=f'{role}_{suffix}.npy';a=e['files'][name];p=EMB[f]/name;historical(p)
                pin(p,a['sha256'],'G3 cache',a['bytes'])
        file=D/'frozen_rules'/f'{f}_nested_160_rules.json'
        historical(file);pin(file,d['outputs']['frozen_rules'][f],'nested historical')
        for profile in PFS:
            if profile!='Origin':
                for part in ('centroids','gd_codes','g_codes'):
                    p=G/'raw'/f/(profile+'_'+part+'.npy');historical(p)
                    if part!='g_codes':pin(p,npins[p],'identical to NP codec')
            for field in ('k_scores','k_ranks','u_max'):
                p=G/'raw'/f/f'test_{profile}_{field}.npy';historical(p)
                require(p.as_posix() in verified,'score')
    log('provenance',3,4,'official 24 score, rank and max arrays and both fixed codec families')
    a,b,s=[read(p)for p in (N/'rules/selected.json',N/'rules/frozen.json',W/'rules/frozen.json')]
    cov=coverage(a,b,s)
    require(s['settings']['roles']['inner_fit']==z['cohorts']['inner_fit']and
        s['settings']['roles']['inner_Kd']==z['cohorts']['inner_Kd']and s['unchanged']==48 and not s['seen_holdout_this_run'],'S6')
    path=U/'02_coverage.csv';table(path,cov)
    v=dict(status='PASS',at=now(),preseal=PRE,env=environment,active=active,why=refs,archive=archives,
        historical=roots,source_count=len(verified)+len(m['files']),bytes_hashed_cached=sum(x['bytes']for x in verified.values()),
        S1_rechecked=len(old['pins']),extraction=extraction,selection=sel,guards=fr,common_unchanged=48,selective=4,
        B=516,A=260,coverage=info(path),candidate_only_from_stage6=True,
        permissions=dict(local_academic=True,external=False,approval_proven=False,
            institution=auth['institutional_irb_determination'],lineage_unverified=auth['duke_ms1m_lineage_unverified']),
        resume='check coverage and pin implementation with tests. No experiment performed in provenance step.',
        elapsed_s=round(time.perf_counter()-t,3))
    pin0=write(U/'02_lineage.json',v)
    log('provenance',4,4,'PASS '+pin0,seconds=v['elapsed_s'])
    print('checked',v['source_count'],len(active),v['elapsed_s'],flush=True)
if __name__=='__main__':preflight()
