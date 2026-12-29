"""Immutable local files, version checks and a narrow Python I/O policy."""
from __future__ import annotations
from pathlib import Path
import csv, datetime as dt, hashlib, json, os, sys
import numpy as np

HOME = Path(__file__).resolve().parents[2]
ID = 'btnet_reserve_inner_20261227_v1'
BASE = Path('F:/ronbun_results/btnet_pq_fbcc_v1')
N = BASE/'btnet_np_dev_20261226_v1'
OUT = BASE/ID
SUP = HOME/'publish/support'/ID
CFG = HOME/'configs/experiments/btnet_reserve_inner_v1.json'
PRIOR = HOME/'publish/support'/N.name
NP_MANIFEST = '22997cb39275cd96187abb8d1d1edffed216acc430e4996db193155f41ada60b'
PRESEAL = '51de090c04706c7dae7e7e3ef75a36551a25365a1575493eeca832f3d4c198de'
KST = dt.timezone(dt.timedelta(hours=9))
INPUTS = frozenset(f'private/inner_{fam}_{role}_{part}.npz' for fam in ('Parent','FT')
                   for role in ('fit','Kd') for part in ('features','Origin','PQ64'))
META = frozenset(['run_manifest.json','COMPLETED','checks/preflight.json','checks/inner.json',
                  'checks/source_hashes.json','checks/parameters.json','checks/inner_retrieval.csv'])
CODENAMES = ['__init__.py','common.py','preflight.py','methods.py','analysis.py','run.py','audit.py']
def require(ok, message):
    if not ok: raise ValueError(message)
def now():
    return dt.datetime.now(KST).isoformat(timespec='milliseconds')
def digest(blob):
    return hashlib.sha256(blob).hexdigest()
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(Path(p).read_text('utf-8-sig'))
def rows(p):
    with Path(p).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def native(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x))
def write(p,x):
    data=json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2,default=native)+'\n'
    with p.open('x',encoding='utf8',newline='\n') as h:h.write(data)
    return digest(data.encode('utf8'))
def table(p,data):
    require(data and all(set(q)==set(data[0]) for q in data),'CSV schema '+p.name)
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(data)
def log(stage,done,total,detail,**more):
    item=dict(kst=now(),stage=stage,done=done,total=total,detail=detail,**more)
    with (SUP/'progress.jsonl').open('a',encoding='utf8',newline='\n') as f:
        f.write(json.dumps(item,ensure_ascii=False,default=native)+'\n')
    print(item['kst'][11:19],stage,f'{done}/{total}',detail,flush=True)
def settings():
    require(sha(SUP/'01_preseal.json')==PRESEAL,'preseal')
    for path,pin in read(SUP/'01_preseal.json')['artifacts'].items():
        require(sha(HOME/path)==pin,'protocol changed '+path)
    cfg=read(CFG)
    require(cfg['run_id']==ID and cfg['prior_sha256']==NP_MANIFEST and cfg['prior_run']==N.name and
            cfg['base']==BASE.as_posix() and cfg['phase']=='stage2_inner_only' and not cfg['stage3'],'scope')
    return cfg
def policy_path(p,writing=False):
    """Python open policy for the evidence volumes. No subpath matching of similar names."""
    name=os.path.normcase(os.path.abspath(os.fspath(p)))
    if name.startswith('\\\\?\\'): name=name[4:]
    if name.startswith('\\\\'): return False
    if name.startswith('f:'):
        if name==str(OUT).lower() or name.startswith(str(OUT).lower()+'\\'):return True
        return not writing and name in VALID_INPUTS
    if writing:return name.startswith(str(SUP).lower()+'\\') or name==os.path.abspath(os.devnull).lower()
    return not (name.endswith(('.pt','.pth','.safetensors','.pkl','.mat','.npz','.npy','.jpg','.jpeg','.bmp','.png')) and 'site-packages' not in name)
VALID_INPUTS={os.path.normcase(str(N/p)) for p in INPUTS|META}
class Access:
    """Log high-level Python reads on F:. An audit hook, not an OS sandbox."""
    def __init__(self):
        self.reads=set()
        self.denied=[]
    def hook(self,event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto','socket.bind','os.system','subprocess.Popen'):
            self.denied.append(event)
            raise PermissionError('no network/child process in experiment')
        if event not in ('open','os.listdir','os.scandir'):return
        path=args[0]
        if not isinstance(path,(str,bytes,os.PathLike)):return
        path=os.fsdecode(path)
        writing=event=='open' and bool(args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND))
        if not policy_path(path,writing):
            self.denied.append(event+':'+path)
            raise PermissionError('outside sealed I/O contract: '+path)
        if not writing and os.path.normcase(os.path.abspath(path)) in VALID_INPUTS:
            self.reads.add(Path(path).relative_to(N).as_posix())
    def install(self):
        sys.addaudithook(self.hook)
        return self
    def record(self):
        return dict(prior_files=sorted(self.reads),denied=self.denied,
            scope='Python audit hook for file opens on F: and Python socket calls after dependency imports, not kernel isolation')
def load_npz(fam,role,part,meta):
    rel=f'private/inner_{fam}_{role}_{part}.npz'
    require(rel in INPUTS,'not an approved inner input')
    p=N/rel
    require(p.resolve()==p,'inner path redirect')
    blob=p.read_bytes()
    require(digest(blob)==meta[rel]['sha256'] and len(blob)==meta[rel]['bytes'],'source hash '+rel)
    import io
    with np.load(io.BytesIO(blob),allow_pickle=False) as a:return {k:a[k] for k in a.files}
def selected_pins():
    require(sha(N/'run_manifest.json')==NP_MANIFEST and (N/'COMPLETED').read_text('ascii').strip()==NP_MANIFEST,'prior seal')
    m=read(N/'run_manifest.json')
    require(m['status']=='completed' and m['run_id']==N.name and not m['official_test'],'prior scope')
    return m
def source_code():
    return {p.relative_to(HOME).as_posix():sha(p) for p in
            [*[HOME/'research/btnet_reserve'/file for file in CODENAMES],HOME/'tests/research/test_btnet_reserve.py']}
def bootstrap_runtime():
    for t in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[t]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.dont_write_bytecode=True
