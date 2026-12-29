"""Narrow provenance, loading, output and phase gates. No GPU, image or model access."""
from pathlib import Path
from collections import Counter
import os,sys,io,csv,json,time,traceback,hashlib
from research.btnet_reserve import common as c
from research.btnet_reserve.common import (sha,read,write,digest,require,rows,table,now,native)
c.bootstrap_runtime()
import numpy as np

H,N,R,S=c.HOME,c.N,c.OUT,c.SUP
ID='btnet_selective_inner_20261227_v1'
U=H/'publish/support'/ID
Y=c.BASE/ID
CFG=H/'configs/experiments/btnet_selective_inner_v1.json'
PRE='c7724174ec3027a05ae94f7d248e07431d39c344ed8861981ed0024032851177'
SEAL=U/'04_code_seal.json'
FAMS=('FT','Parent')
PFS=('PQ64','Origin')
METHODS=('Constant','Global-safe','FBCC','C','D','NP-C')
GUARDS=('empirical','cluster95')
ROUTES=(7,14,28,112)
B=[(m,g) for m in METHODS for g in GUARDS]+[('FBCC','selective')]
A=(*METHODS,'selective')
NO_SCORE=frozenset(c.META)
FIT=frozenset(k for k in c.INPUTS if '_fit_' in k)
PAIR=tuple(f'{f}_{p}_v{v}' for f in FAMS for p in PFS for v in range(4))
ROOT={'run_manifest.json','COMPLETED'}
RL={f'rules/{k}.json' for k in PAIR}
HISTORY={'checks/B_frozen.json','summary/B_folds.csv','summary/B_pooled.csv',
          *(f'private/{k}.npz' for k in PAIR),*(f'checks/{k}.json' for k in PAIR)}
def source_files(stage):
    return {'preflight':(NO_SCORE,ROOT|RL),
            'freeze':(NO_SCORE|FIT,ROOT|RL),
            'validate':(NO_SCORE|c.INPUTS,ROOT|RL|HISTORY),
            'audit':(NO_SCORE|c.INPUTS,ROOT|RL|{'summary/B_pooled.csv','summary/B_folds.csv'})}[stage]
def norm(p):
    k=os.path.normcase(os.path.abspath(os.fsdecode(p)))
    if k.startswith('\\\\?\\'):k=k[4:]
    return k
class IO:
    """Process-level Python opens. Staged input allowlists do not imply kernel isolation."""
    def __init__(self,stage):
        self.stage=stage
        self.allow={norm(root/k):root.name+'/'+k for root,keys in zip([N,R],source_files(stage)) for k in keys}
        self.own=(norm(U)+os.sep,norm(Y)+os.sep)
        self.count=Counter()
        self.denied=[]
    def ok(self,path,writing=False):
        key=norm(path)
        if key.startswith('\\\\'):return False
        if key.startswith(self.own) or key==norm(Y):return True
        if writing:return key==norm(os.devnull)
        if key.startswith('f:'):return key in self.allow
        return not (key.endswith(('.npy','.npz','.pt','.pth','.safetensors','.pkl','.mat','.jpeg','.jpg','.bmp','.png'))
                    and 'site-packages' not in key)
    def hook(self,event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.bind','os.system','subprocess.Popen'):
            self.denied.append(event)
            raise PermissionError(event)
        if event not in ('open','os.scandir','os.listdir'):return
        p=args[0]
        if not isinstance(p,(str,bytes,os.PathLike)):return
        writing=event=='open' and bool(args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND))
        if not self.ok(p,writing):
            self.denied.append(str(p))
            raise PermissionError('outside scope '+str(p))
        key=norm(p)
        if key in self.allow and event=='open':self.count[self.allow[key]]+=1
    def install(self):sys.addaudithook(self.hook);return self
    def report(self):
        require(not self.denied,'forbidden access')
        return dict(stage=self.stage,reads=dict(sorted(self.count.items())),denied=self.denied,
          scope='Python audit hook after dependency imports. Only permitted prior files on F:, and local result writes, no Python sockets or children.')
def config():
    require(sha(U/'01_preseal.json')==PRE,'preseal')
    for f,h in read(U/'01_preseal.json')['artifacts'].items():require(sha(H/f)==h,'pre-registration drift '+f)
    z=read(CFG)
    require((ID,N.name,R.name,c.BASE.as_posix())==(z['run_id'],z['source'],z['previous'],z['base']) and
        z['primary']==['FT','PQ64','FBCC'] and z['stage2']==read(U/'00_start.json')['source_R'] and z['source_pin']==c.NP_MANIFEST,
        'source contract')
    require(tuple(z['methods'])==METHODS and tuple(z['guards'])==GUARDS and z['target_pct']==z['hypotheses']==1 and
            z['candidate']==list(B[-1]) and set(map(tuple,z['comparators']))==set(B[:-1]),'methods')
    return z
def info(p):
    return dict(bytes=p.stat().st_size,sha256=sha(p))
def list_info(files,base=Y):
    return {p.relative_to(base).as_posix():info(p) for p in sorted(files)}
def pinned(expected,root=Y):
    for k,item in expected.items():require(info(root/k)==item,'drift '+k)
def code():
    p=[*sorted((H/'research/btnet_selective').glob('*.py')),H/'tests/research/test_btnet_selective.py']
    return list_info(p,H)
def check_seal():
    s=read(SEAL)
    require(s['status']=='SEALED' and s['preseal']==PRE and code()==s['new_code'] and
            s['tests_passed']>0,'code or tests')
    pinned(s['support'],U)
    return sha(SEAL)
def marker(p,h):
    with p.open('x',encoding='ascii',newline='\n') as f:f.write(h+'\n')
def export(p,**values):
    with p.open('xb')as f:np.savez_compressed(f,**values)
def arrays(data):
    with np.load(io.BytesIO(data),allow_pickle=False)as f:
        require(len(f.files)==len(set(f.files)),'duplicate keys')
        return {k:f[k]for k in f.files}
def blob(root,rel,meta):
    p=root/rel
    require(p.resolve()==p,'redirect')
    data=p.read_bytes()
    require(dict(bytes=len(data),sha256=digest(data))==meta[rel],'prior hash '+rel)
    return data
def legacy(rel,meta):
    return json.loads(blob(R,rel,meta).decode('utf-8-sig'))
def old_rows(name,meta):
    return list(csv.DictReader(io.StringIO(blob(R,'summary/'+name+'.csv',meta).decode('utf-8-sig'))))
def log(phase,n,total,text,**stats):
    ev=dict(kst=now(),phase=phase,done=n,total=total,detail=text,**stats)
    with (U/'progress.jsonl').open('a',encoding='utf8',newline='\n')as f:
        f.write(json.dumps(ev,default=native,allow_nan=False)+'\n')
    print(ev['kst'][11:19],phase,str(n)+'/'+str(total),text,stats,flush=True)
def fail(stage):
    write(U/(stage+'_error_'+str(time.time_ns())+'.json'),dict(status='HOLD',stage=stage,at=now(),error=traceback.format_exc()))
def contract(stage,io):
    from research.btnet_reserve.preflight import verify_sources
    z=config()
    old=c.settings()
    for k in ('models','profiles','methods','splits','gallery_ids','cluster_seed','diagnostic_seed_k','diagnostic_seed_u','replicates','calibration_min'):
        require(z[k]==old[k],'old contract '+k)
    require(sha(R/'run_manifest.json')==z['stage2']==(R/'COMPLETED').read_text('ascii').strip()
       and sha(S/'support_manifest.json')==z['stage2_support'],'inner evidence')
    sm=read(S/'support_manifest.json')
    prev=read(R/'run_manifest.json')
    require(prev['status']=='completed' and prev['run_id']==R.name and sm['main_run_hash']==z['stage2'] and
       not any(prev[k] for k in ('uses_development_safety','uses_reserved_validation','uses_official_test')),'parent status')
    for k in ['04_code_seal.json','02_folds.csv','02_preflight.json','01_protocol.md']:
        require(info(S/k)==sm['files'][k],'earlier evidence '+k)
    require(sha(S/'04_code_seal.json')==prev['code_seal'] and read(S/'04_code_seal.json')['new_code']==c.source_code(),'legacy code')
    manifest,proof=verify_sources(old)
    prior=read(S/'02_preflight.json')
    require(prior['status']=='PASS' and all(v==prior[k] for k,v in proof.items())
          and sha(S/'02_folds.csv')==prior['split_sha256'],'role pin')
    require(proof['local_academic_basis'] and proof['no_redistribution'] and not proof['institutional_clearance']
             and proof['lineage_unverified'],'academic use scope')
    proof.update(approval_scope='Stage 5 internal only, no held or official data. Limited local academic use. Institutional review and lineage remain unverified.',
               stage2_manifest=z['stage2'],folds_pin=prior['split_sha256'],old_rules={f:prev['files'][f]for f in sorted(RL)})
    require(all(manifest['files'][rel]==proof['inputs'][rel] for rel in c.INPUTS),'NP files')
    if stage!='preflight':
        require(read(U/'02_provenance.json')['proof']==proof,'preflight conflict')
    return z,proof,prev['files']
def preflight():
    clock=time.monotonic()
    from research.btnet_reserve.preflight import verify_sources
    ac=IO('preflight').install()
    z,p,files=contract('preflight',ac)
    parts=rows(S/'02_folds.csv')
    require(len(parts)==8,'two roles')
    for role in ('fit','Kd'):
        group=[q for q in parts if q['role']==role]
        require({int(q['fold']) for q in group}==set(range(4)) and
           [sum(int(t[k])for t in group) for k in ['ids','n']]==z['inner'][role],'inner totals')
    for tag in PAIR:
        q=legacy('rules/'+tag+'.json',files)
        v=q['split']['check']
        train,cal=q['training'],q['calibration']
        require(q['split']==z['splits'][v] and set(q)=={'key','sealed_at','training','calibration','split'} and
           tag==q['key']['family']+'_'+q['key']['profile']+'_v'+str(v),'only prior rules')
        require(train['source_U']['ids']==248 and train['source_K']['ids']==1000 and
              train['source_U']['folds']==train['source_K']['folds']==z['splits'][v]['fit']
              and cal['source']['folds']==[z['splits'][v]['temp']] and cal['source']['ids']==124,
              'earlier fold sources')
        require(len(train['directions'])==2 and not train['inner_insufficient'],'two inner directions')
    require(not Y.exists(),'output exists')
    write(U/'02_provenance.json',dict(status='PASS',at=now(),n_rules=16,roles=parts,proof=p,io=ac.report(),
         wall_s=time.monotonic()-clock,held_access=False,safety_access=False,prior_validation_outcomes=False,preseal=PRE))
    log('preflight',16,16,'Rule provenance, role counts, source and use restrictions verified.')
if __name__=='__main__':
    try:preflight()
    except Exception:fail('preflight');raise
