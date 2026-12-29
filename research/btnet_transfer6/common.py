"""Read-once development gates and provenance. No image or FR model import."""
from pathlib import Path
import os,sys,time,json,platform,traceback
from collections import Counter
from importlib.metadata import version
from research.btnet_reserve import common as c
from research.btnet_reserve.common import sha,read,rows,table,write,digest,require,now,native
c.bootstrap_runtime()
from research.btnet_selective import common as f5
from research.btnet_frozen_dev import common as f3
from research.btnet_frozen_dev.common import pin_dict,info,unique_write,marker
from research.btnet_selective.common import FAMS,PFS,METHODS,ROUTES,B
import numpy as np

ID='btnet_selective_transfer_20261228_v1'
H,N,R,S,T,V,J,L=f3.H,f3.N,f3.R,f3.S,f3.T,f3.V,f5.U,f5.Y
Y=c.BASE/ID
U=H/'publish/support'/ID
PKG=H/'research/btnet_transfer6'
TEST=H/'tests/research/test_btnet_transfer6.py'
CFG=H/'configs/experiments/btnet_selective_transfer_v1.json'
PRE='2f51e685ed5d4a142a1fb19670654827e3aa1a1b5cc9ef6ea135e13b43402317'
SEAL=U/'04_code_seal.json'
A=[(s,'matched')for s in f5.A]
PAIRS=tuple((fam,pf) for fam in FAMS for pf in PFS)
SOURCES={f'rules/{f}_{p}_v{v}.json' for f,p in PAIRS for v in (2,0)}
def listing(paths,root=Y):return f3.listing(paths,root)
def pinned(mapping,root=Y):f3.check_listing(mapping,root)
def snapshot():return listing([*PKG.glob('*.py'),TEST],H)
def cfg_check():
    require(sha(U/'01_preseal.json')==PRE,'registration')
    for rel,x in read(U/'01_preseal.json')['artifacts'].items():require(sha(H/rel)==x,'spec '+rel)
    z=read(CFG)
    h0=read(U/'00_start.json')
    m=h0['stage5_t1_check']
    v=f5.config();b=f3.settings()
    require(ID==z['run_id'] and z['base']==Y.parent.as_posix() and z['stage5']==L.name
            and z['stage3']==V.name and z['source']==N.name and z['stage3_pin']==h0['stage3_manifest_digest_only']
            and z['stage5_pin']==m['run_sha'],'identity')
    require(sha(J/'09_final.json')==m['receipt'] and sha(J/'support_manifest.json')==m['support']
        and m['preregistered']==f5.PRE and f5.check_seal()==m['code'] and
        sha(T/'support_manifest.json')==h0['stage3_support'] and f3.code_check()==h0['stage3_code'],'source code')
    prev=read(J/'09_final.json')
    require(prev['status']=='PASS' and prev['decision']==m['decision'] and
        prev['decision']['result']=='KEEP_FOR_FOLLOWUP' and all(prev['decision']['checks'].values())
        and prev['decision']['metrics']['selective']['met']==4 and not prev['decision']['A_used'],'entry gate')
    for k in ('models','profiles','methods','guards','candidate','primary','hypotheses','target_pct','routes',
            'gallery_ids','P_ids','minimum_each_training_direction_and_temp','calibration_min','ties',
            'adoption','comparators','replicates','stage2','stage2_support','source_pin'):
        require(v[k]==z[k],'S5 drift '+k)
    for k in ('roles','allowed_fp','bootstrap','models','profiles','methods','guards','primary'):
        require(b[k]==z[k],'S3 drift '+k)
    require(z['risk_halves']==[dict(folds=[0,1],stage2_original_check=2),dict(folds=[2,3],stage2_original_check=0)]
      and z['held_visits']==z['hypotheses']==z['target_pct']==1 and not any(z[k] for k in
        ['official','independent_confirmation','formal_fpir_guarantee','fit_basis','fit_fr','fit_pq','all_reject_is_success']),'scope')
    return z
def code_check():
    z=read(SEAL)
    require(z['status']=='SEALED' and z['preseal']==PRE and z['new_code']==snapshot() and z['tests_passed']>0,'code')
    pinned(z['support'],U)
    return sha(SEAL)
def log(step,done,total,detail,**kwargs):
    x=dict(at=now(),step=step,done=done,total=total,detail=detail,**kwargs)
    with (U/'progress.jsonl').open('a',encoding='utf8',newline='\n')as f:f.write(json.dumps(x,ensure_ascii=False,default=native)+'\n')
    print(x['at'][11:19],step,f'{done}/{total}',detail,kwargs,flush=True)
def receipt(phase,obj,flag,upfile):
    t=dict(at=now(),phase=phase,status='PASS',**obj)
    key=write(Y/'checks'/(phase+'.json'),t)
    marker(Y/flag,key)
    write(U/upfile,dict(status='PASS',time=t['at'],phase=phase,receipt=key,flag=flag,elapsed_s=t['elapsed_s']))
    return key
def load_receipt(phase,flag,upfile,code):
    p=Y/'checks'/(phase+'.json');pin=sha(p)
    r=read(p)
    require((Y/flag).read_text('ascii').strip()==pin==read(U/upfile)['receipt'] and
         r['status']=='PASS' and r['phase']==phase and r['code']==code and r['preseal']==PRE,'phase '+phase)
    pinned(r['files'])
    return r,pin
def env():
    import torch
    require(sys.version_info[:2]==(3,11) and not torch.cuda.is_initialized() and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU gate')
    return dict(exe=sys.executable,python=platform.python_version(),libraries={k:version(k) for k in ('torch','scipy','numpy','threadpoolctl')},
                threads=1,cuda_initialized=False,platform=platform.machine(),pid=os.getpid())

def permits(stage):
    root=set(f3.ROOT)
    if stage=='preflight':
        return {N:set(c.META)|{'checks/selection.json','rules/selected.json'},R:root,L:root,V:root}
    if stage=='inner':
        return {N:set(c.META)|f5.FIT|{'checks/selection.json','rules/selected.json'},R:root|SOURCES}
    if stage=='safety':
        return {N:root|f3.SCORES['safety']|{'checks/safety_retrieval.csv','checks/safety.json','checks/freeze.json',
                   'rules/frozen.json','private/roster_safety.npz'},
                V:{'FROZEN','checks/freeze.json','rules/frozen.json'}}
    if stage=='evaluate':return {N:f3.ALLOWED['evaluate']}
    if stage=='audit':
        return {V:root|{'checks/evaluation.json','EVALUATED','private/events.npz','summary/conditions.csv','summary/branches.csv','summary/partition.csv'}}
    if stage in ('matched','summary','synthetic'):return {}
    raise ValueError(stage)
class Access:
    """Python audit allow-list after trusted imports. No claim of OS-level isolation."""
    def __init__(self,stage):
        self.stage=stage;self.seen=Counter();self.denied=[]
        self.allowed={f3.norm(root/k):root.name+'/'+k for root,items in permits(stage).items() for k in items}
        self.owned=(f3.norm(Y)+os.sep,f3.norm(U)+os.sep)
        self.t=f3.norm(T)+os.sep
        self.permitted_t={f3.norm(T/k)for k in ('01_preseal.json','00_start.json','01_protocol.md','03_code_seal.json',
                                              '02_tests.txt','support_manifest.json')}
        if stage=='safety':self.permitted_t.add(f3.norm(T/'04_frozen.json'))
        self.ready=False
    def ok(self,p,writing=False):
        x=f3.norm(p)
        if x.startswith('\\\\'):return False
        if x.startswith(self.owned) or x==f3.norm(Y):return True
        if writing:return x==f3.norm(os.devnull)
        if x.startswith('f:'):
            if self.stage=='evaluate' and x in self.allowed and not self.ready:return False
            return x in self.allowed
        if x.startswith(self.t):return x in self.permitted_t
        if x.startswith(f3.norm(H/'publish')+os.sep):
            if x.startswith(tuple(f3.norm(t)+os.sep for t in (S,J,c.PRIOR))):return not x.endswith(('.npz','.npy','.pt'))
            return x==f3.norm(H/'publish/support/survface_btnet_campaign_20261225_v1/00_gate0_authority_academic_basis.json')
        return not (x.endswith(('.npz','.npy','.mat','.safetensors','.pt','.pth','.jpg','.png','.jpeg','.bmp','.pkl'))
                    and 'site-packages' not in x)
    def hook(self,event,args):
        if event in ('os.system','subprocess.Popen','socket.connect','socket.getaddrinfo','socket.sendto','socket.bind'):
            self.denied.append(event);raise PermissionError(event)
        if event not in ('open','os.scandir','os.listdir'):return
        p=args[0]
        if not isinstance(p,(str,bytes,os.PathLike)):return
        write_op=event=='open' and bool(args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND))
        if not self.ok(p,write_op):
            self.denied.append(str(p));raise PermissionError('forbidden '+str(p))
        name=f3.norm(p)
        if event=='open' and name in self.allowed:
            key=self.allowed[name]; self.seen[key]+=1
            if key.endswith('.npz') and self.seen[key]>1:
                self.denied.append(key);raise PermissionError('no second read '+key)
    def install(self):sys.addaudithook(self.hook);return self
    def record(self):
        require(not self.denied and set(self.seen)==set(self.allowed.values()),'access evidence '+str(set(self.seen)^set(self.allowed.values())))
        return dict(stage=self.stage,source_opens=dict(sorted(self.seen.items())),denied=self.denied,
             method='Python open restrictions after library imports, prior F: reads, writes, Python network and subprocesses.')
def exception(stage):
    write(U/(stage+'_error_'+str(time.time_ns())+'.json'),dict(at=now(),stage=stage,status='HOLD',error=traceback.format_exc(),
          validation_entered=(Y/'checks/validation.entered.json').exists(),heldout_retry_allowed=False))
