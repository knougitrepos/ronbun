"""Local CPU only. Immutable inputs, explicit completion gates and new files."""
from pathlib import Path
import os,sys,hashlib,datetime as dt,json,csv,platform
from importlib.metadata import version
import numpy as np
ID='btnet_official_transfer7_20261228_v1'
H=Path(__file__).resolve().parents[2]
U=H/'publish/support'/ID
CFG=H/'configs/experiments/btnet_official_transfer7_v1.json'
PRE='a0bc6935cb0b5706ac0abcedf649d2195b4aad1ae337a8e8cdfb605378b2f1d5'
F=Path('F:/ronbun_results/btnet_pq_fbcc_v1')
Y=F/ID
S=U.parent
ARCH=Path('F:/ronbun_archive')
S1=S/'btnet_transfer_diagnostic_20261227_v1'
S4=S/'btnet_branch_diagnosis_stage4_20261227_v1'
STAGES={n:F/('btnet_'+s)for n,s in [(2,'reserve_inner_20261227_v1'),(3,'frozen_dev_holdout_20261227_v1'),
    (5,'selective_inner_20261227_v1'),(6,'selective_transfer_20261228_v1')]}
W=STAGES[6]
N=F/'btnet_np_dev_20261226_v1'
G2=F.parent/'btnet_survface_v1/btnet_sf_shared_S_20261225T045329_a9e2543ece8c'
G3=F.parent/'btnet_g3_v1'
EMB={'FT':G3/'btnet_g3a_ft_official_emb_20261225_v3','Parent':G3/'btnet_g3b_parent_official_emb_20261225_v1'}
G4=F/'btnet_g4_crossval_20261225_v1'
G=F/'btnet_g5_g7_pq_fbcc_20261225_v1'
D=F/'btnet_g5_g7_nested_d_20261226_v1'
C=S/'survface_btnet_campaign_20261225_v1'
Q=F.parent/'facex_workflow/reproduction/survface_v1'
PKG=H/'research/btnet_transfer7'
TEST=H/'tests/research/test_btnet_transfer7.py'
SEAL=U/'03_code_seal.json'
FAMS=('FT','Parent')
PFS=('Origin','PQ32','PQ64','PQ128')
LEVELS=(20,10,5,1)
METHODS=('Constant','Global-safe','FBCC','C','D','NP-C','Equal-U','NP-full')
GUARDS=('empirical','cluster95')
ROUTES=(7,14,28,112)
NU,NK=121736,60423
PAIRS=[(f,p)for f in FAMS for p in PFS]
KEYS=[f'{f}_{p}_{t}'for f,p in PAIRS for t in LEVELS]
SELECT={f'{f}_{p}_1'for f in FAMS for p in ('Origin','PQ64')}
STEPS=['inputs','fixed','matched','summaries','inference_stats','audit']
FLAGS=['READY','B_LOCKED','A_LOCKED','SUMMARIZED','INTERVALS','AUDITED']
def require(ok,why):
    if not ok:raise ValueError('HOLD '+str(why))
def now():return dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec='milliseconds')
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def info(p):return dict(bytes=p.stat().st_size,sha256=sha(p))
def listing(files,root=Y):return {p.relative_to(root).as_posix():info(p)for p in sorted(files)}
def verify(root,files):
    for k,v in files.items():
        p=root/k
        require(p.resolve().is_relative_to(root.resolve()) and info(p)==v,'pin '+k)
def native(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return v.as_posix()
    raise TypeError(type(v))
def digest(item):return hashlib.sha256(json.dumps(item,sort_keys=True,allow_nan=False,default=native).encode()).hexdigest()
def write(p,v):
    s=json.dumps(v,ensure_ascii=False,allow_nan=False,default=native,indent=2)+'\n'
    with p.open('x',encoding='utf8',newline='\n')as f:f.write(s)
    return sha(p)
def add(p,s):
    with p.open('x',encoding='utf8',newline='\n')as f:f.write(s.rstrip()+'\n')
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def table(p,x):
    require(len(x)>0 and all(r.keys()==x[0].keys()for r in x),'csv schema '+p.name)
    with p.open('x',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(x[0]),lineterminator='\n')
        w.writeheader();w.writerows(x)
    return p
def save(p,**kw):
    require(all(isinstance(v,np.ndarray) and not v.dtype.hasobject for v in kw.values()),'data-only NPZ')
    with p.open('xb')as h:np.savez(h,**kw)
    return p
def load(p):
    with np.load(p,allow_pickle=False)as a:return {k:a[k]for k in a.files}
def log(step,i,n,text,**extra):
    a=dict(at=now(),phase=step,done=i,total=n,detail=text,**extra)
    with (U/'progress.jsonl').open('a',encoding='utf8',newline='\n')as f:f.write(json.dumps(a,default=native,ensure_ascii=False)+'\n')
    print(a['at'][11:19],step,f'{i}/{n}',text,flush=True)
def env():
    require(sys.version_info[:2]==(3,11) and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and
      os.environ.get('OPENBLAS_NUM_THREADS')=='1' and os.environ.get('OMP_NUM_THREADS')=='1' and
      'torch' not in sys.modules,'CPU-only host')
    return dict(python=platform.python_version(),platform=platform.platform(),executable=sys.executable,pid=os.getpid(),
        packages={k:version(k)for k in ['numpy','scipy','threadpoolctl']},threads=1,cuda=False)
def config():
    require(sha(U/'01_preseal.json')==PRE,'preseal');verify(H,read(U/'01_preseal.json')['paths'])
    z=read(CFG)
    require(z['run_id']==ID and z['base']==F.as_posix() and z['KEEP_RAW_RESULTS'] is True and
      z['models']==list(FAMS)and z['profiles']==list(PFS)and z['targets']==list(LEVELS)and
      z['methods']==list(METHODS)and z['guards']==list(GUARDS) and z['branches']==list(ROUTES)and
      z['steps']==STEPS and set(z['selective'])==SELECT and not any(z['gates'].values()),'scope')
    return z
def snap():return listing([*PKG.glob('*.py'),TEST],H)
def lockcode():
    rec=read(SEAL)
    require(rec['code']==snap() and rec['status']=='SEALED'and rec['preseal']==PRE and rec['tests']>0,'code')
    verify(U,rec['support'])
    return sha(SEAL)
def receipt(i):
    v=Y/'checks'/(STEPS[i]+'.json');q=sha(v);r=read(v)
    require(r['status']=='PASS' and r['code']==lockcode() and r['phase']==STEPS[i] and
        q==(Y/FLAGS[i]).read_text('ascii').strip()==read(U/f'0{i+4}_{STEPS[i]}.json')['pin'],'prior step '+str(i))
    return r,q
def locked_inputs():
    z=read(U/'02_lineage.json')
    require(z['status']=='PASS' and z['preseal']==PRE,'source')
    return z
def external(p,src):
    key=p.as_posix()
    require(key in src['active'] and info(p)==src['active'][key],'unverified cached input '+p.name)
    return p
def cond(key,a,b):
    f,p,t=key.split('_')
    return dict(family=f,profile=p,target_pct=int(t),method=a,guard=b)
def order(key,protocol):
    require(key in KEYS and protocol in ('A','B'),'grid')
    spec=[(m,g)for m in METHODS for g in (GUARDS if protocol=='B' else ('matched',))]
    if key in SELECT:spec.append(('FBCC','selective')if protocol=='B'else('selective','matched'))
    return spec
def log_file(stage):
    return U/(f'0{STEPS.index(stage)+4}_'+stage+'_log.txt')
