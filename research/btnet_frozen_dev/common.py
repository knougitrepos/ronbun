"""Immutable gates and I/O evidence for a single development replay."""
from __future__ import annotations
from pathlib import Path
import csv, io, json, os, sys, time, traceback
from collections import Counter
from research.btnet_reserve import common as c
from research.btnet_reserve.common import (sha, read, write, digest, rows, table, now, require, native)
c.bootstrap_runtime()
import numpy as np

H, N, R, S = c.HOME, c.N, c.OUT, c.SUP
ID = 'btnet_frozen_dev_holdout_20261227_v1'
T, V = H/'publish/support'/ID, c.BASE/ID
CFG = H/'configs/experiments/btnet_frozen_dev_v1.json'
PRE = '62e07acd26a7771a6f3c3101668f27300953587f3d3f49acdab829a607331047'
S2 = '39ca0cad6197ccc9284914f1878d61f67a730e6b8855f3f1b4226212d4602996'
SEAL = T/'03_code_seal.json'
FAMS = ('FT','Parent')
PFS = ('PQ64','Origin')
BR = (7,14,28,112)
METHODS = ('Constant','Global-safe','FBCC','C','D','NP-C')
GUARDS = ('empirical','cluster95')
ROLES = ('fit','Kd')
ROOT = frozenset(('COMPLETED','run_manifest.json'))
SCORES = {phase: frozenset(f'private/{phase}_{fam}_{role}_{part}.npz'
            for fam in FAMS for role in roles for part in (*PFS,'features'))
          for phase, roles in [('safety',['safety']),('validation',ROLES)]}
PRIOR = frozenset([*c.META,'checks/safety_retrieval.csv','checks/safety.json',
                  'checks/selection.json','checks/freeze.json','rules/selected.json','rules/frozen.json'])
ALLOWED = {
 'freeze': PRIOR | SCORES['safety'] | {'private/roster_safety.npz'},
 'evaluate': ROOT | SCORES['validation'] | {'checks/validation.json','checks/validation_retrieval.csv',
         'summary/partition.csv', *(f'private/roster_{r}.npz' for r in ['Gd','Kd','fit','safety'])},
 'audit': ROOT | {'checks/parameters.json','checks/fixed.json','summary/B_conditions.csv',
         *(f'private/decision_B_{m}_{pf}_1_{g}.npz' for m in FAMS for pf in PFS for g in GUARDS)}
}
def pin_dict(x):
    return digest(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),
                             allow_nan=False,default=native).encode())
def settings():
    require(sha(T/'01_preseal.json')==PRE,'protocol preseal')
    for path,pin in read(T/'01_preseal.json')['artifacts'].items():
        require(sha(H/path)==pin,'protocol drift '+path)
    cfg=read(CFG)
    require((cfg['run_id'],cfg['prior'],cfg['prior_sha'],cfg['stage2'],cfg['base'])==
            (ID,N.name,c.NP_MANIFEST,R.name,c.BASE.as_posix()),'source')
    require(tuple(cfg['models'])==FAMS and tuple(cfg['profiles'])==PFS and tuple(cfg['methods'])==METHODS
            and tuple(cfg['guards'])==GUARDS and cfg['target_fpir_pct']==1
            and cfg['validation_passes']==1 and not any(cfg[x] for x in ['official','reserve','allow_export']),
            'scope')
    return cfg
def new_code():
    files=[*sorted((H/'research/btnet_frozen_dev').glob('*.py')),H/'tests/research/test_btnet_frozen_dev.py']
    return {p.relative_to(H).as_posix():sha(p) for p in files}
def code_check():
    s=read(SEAL)
    require(s['status']=='SEALED' and s['preseal']==PRE and s['new_code']==new_code() and
            s['tests_passed']>0 and sha(T/'02_tests.txt')==s['test_log'],'executable contract')
    for path,pin in s['reused_code'].items():
        require(sha(H/path)==pin,'dependency drift '+path)
    return sha(SEAL)
def marker(path,value):
    with path.open('x',encoding='ascii',newline='\n') as f:f.write(value+'\n')
def unique_write(path,**a):
    with path.open('xb') as f:np.savez_compressed(f,**a)
def npread(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        require(len(z.files)==len(set(z.files)),'duplicate array fields')
        return {k:z[k] for k in z.files}
def read_np(path):
    return npread(path.read_bytes())
def info(p):
    return dict(bytes=p.stat().st_size,sha256=sha(p))
def listing(paths,base=V):
    return {p.relative_to(base).as_posix():info(p) for p in sorted(paths)}
def check_listing(a,base=V):
    for rel,pin in a.items(): require(info(base/rel)==pin,'evidence drift '+rel)
def stage2(cfg):
    require(sha(R/'run_manifest.json')==cfg['stage2_sha']==(R/'COMPLETED').read_text('ascii').strip()
            and sha(S/'support_manifest.json')==S2,'stage2 seal')
    s2=read(R/'run_manifest.json')
    require(s2['status']=='completed' and not s2['uses_official_test'] and not s2['uses_reserved_validation']
        and not s2['uses_development_safety'] and s2['decision']['eligible'] is False,'stage2 scope')
    pins=read(S/'support_manifest.json')['files']
    for filename in ['04_code_seal.json','02_preflight.json','02_folds.csv']:
        require(info(S/filename)==pins[filename],'stage2 evidence '+filename)
    require(sha(S/'04_code_seal.json')==s2['code_seal'] and
        c.source_code()==read(S/'04_code_seal.json')['new_code'],'stage2 code')
    require(sha(S/'09_final.json')=='8ff3189c3c47222715facc3092b97675f16adc564e88d138de244d9a2480bb92'
        and read(S/'09_final.json')['primary_decision']==cfg['stage2_verdict']=='NOT_ADOPTED'
        and read(S/'09_final.json')['status']=='PASS','stage2 verdict')
def norm(p):
    path=os.path.normcase(os.path.abspath(os.fsdecode(p)))
    return path[4:] if path.startswith('\\\\?\\') else path
class IO:
    """Log Python opens after library initialization. Independent stages have disjoint input rules."""
    def __init__(self,stage):
        self.stage=stage
        self.allowed={norm(N/f):f for f in ALLOWED[stage]}
        self.other={norm(R/f) for f in ROOT}
        self.seen=Counter()
        self.denied=[]
        self.own=(norm(V)+os.sep,norm(T)+os.sep)
    def accept(self,p,writing=False):
        name=norm(p)
        if name.startswith('\\\\'):return False
        if name.startswith(self.own) or name==norm(V):return True
        if writing:return name==norm(os.devnull)
        if name.startswith('f:'):return name in self.allowed or name in self.other
        return not (name.endswith(('.pt','.pth','.safetensors','.pkl','.mat','.npz','.npy','.jpg','.jpeg','.bmp','.png'))
                    and 'site-packages' not in name)
    def hook(self,event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.bind','os.system','subprocess.Popen'):
            self.denied.append(event)
            raise PermissionError('no network or sub-processes')
        if event not in ('open','os.listdir','os.scandir'):return
        p=args[0]
        if not isinstance(p,(str,bytes,os.PathLike)):return
        writing=event=='open' and bool(args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND))
        if not self.accept(p,writing):
            self.denied.append(str(p))
            raise PermissionError('outside phase scope '+str(p))
        name=norm(p)
        if event=='open' and name in self.allowed:
            key=self.allowed[name]
            self.seen[key]+=1
            if key.endswith('.npz') and self.seen[key]>1:
                self.denied.append(key)
                raise PermissionError('no second input pass')
    def install(self):
        sys.addaudithook(self.hook)
        return self
    def record(self):
        require(not self.denied and set(self.seen)==ALLOWED[self.stage],
                'phase reads '+str(set(self.seen)^ALLOWED[self.stage]))
        return dict(stage=self.stage,prior_opens=dict(sorted(self.seen.items())),denied=self.denied,
             scope='Python audit hook after imports, F drive prior reads, Python writes/child processes/sockets. No OS isolation claim.')
class Prior:
    def __init__(self,m):
        self.m=m
        self.used={}
    def blob(self,rel,step=None):
        p=N/rel
        require(rel not in self.used and p.resolve()==p,'duplicate or redirected source '+rel)
        buf=p.read_bytes()
        pin=self.m['files'][rel]
        require(len(buf)==pin['bytes'] and digest(buf)==pin['sha256'],'prior input '+rel)
        if step is not None: require(step['artifacts'][rel]==pin['sha256'],'phase pin '+rel)
        self.used[rel]=pin
        return buf
    def csv(self,rel,step=None):
        return list(csv.DictReader(io.StringIO(self.blob(rel,step).decode('utf-8-sig'))))
    def json(self,rel,step=None):
        return json.loads(self.blob(rel,step).decode('utf-8-sig'))
    def data(self,rel,step=None):
        return npread(self.blob(rel,step))
    def receipt(self,name,prev):
        from research.btnet_np.contract import CONFIG_PIN, PROTOCOL_PIN
        x=self.json(f'checks/{name}.json')
        m=self.m
        require(x['run_id']==N.name and x['stage']==name and x['status']=='PASS' and
                x['previous']==prev and x['protocol']==PROTOCOL_PIN and x['config']==CONFIG_PIN,
                'prior chain '+name)
        require(all(m['code'][k]==v for k,v in x['code'].items()),'prior code '+name)
        require(all(m['files'][k]['sha256']==v for k,v in x['artifacts'].items()),'prior receipt pins '+name)
        return x
    def step_hash(self,name):
        return self.m['files'][f'checks/{name}.json']['sha256']
def log(stage,current,total,detail):
    record=dict(kst=now(),phase=stage,done=current,total=total,detail=detail)
    with (T/'progress.jsonl').open('a',encoding='utf-8',newline='\n') as f:
        f.write(json.dumps(record,ensure_ascii=False)+'\n')
    print(record['kst'][11:19],stage,current,'/',total,detail,flush=True)
def exception(stage):
    write(T/(stage+'_error_'+str(time.time_ns())+'.json'),dict(kst=now(),status='HOLD',
          stage=stage,error=traceback.format_exc(),reentry_allowed=False))
