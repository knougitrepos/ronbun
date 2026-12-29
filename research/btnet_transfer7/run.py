"""Default plan is read-only. Each signed call finishes a single dependent step."""
import sys,time,traceback,os
from pathlib import Path
from threadpoolctl import threadpool_limits
from . import common as d,events,inputs,stats,audit
from .common import U,Y,SEAL,STEPS,FLAGS,ID,PRE,require,sha,read,write,info,add,log

PHASES=(inputs.inputs,events.fixed,events.matched,events.summaries,stats.inference_stats,audit.audit)
class FileGate:
    """Python application-level guard following imports, not OS isolation."""
    def __init__(self,step):
        self.allowed=set()
        if step=='inputs':
            self.allowed={Path(k).resolve()for k in d.locked_inputs()['active']}
            self.allowed.update((d.D/'raw'/f'{f}_predicted_thresholds_160.npz').resolve() for f in d.FAMS)
        self.probe_root=d.F.parent.resolve()
        self.writes=(U.resolve(),Y.resolve())
        self.external={};self.denied=[]
    def __call__(self,event,args):
        if event.startswith('socket.')or event in ('subprocess.Popen','os.system','os.remove','os.rmdir','os.rename'):
            self.denied.append(event);raise PermissionError(event)
        if event!='open' or not isinstance(args[0],(str,bytes,Path)):return
        name,mode,flags=args
        if os.fsdecode(name).lower()==os.devnull:return
        p=Path(os.fsdecode(name)).resolve()
        wr=bool(flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
        if any(p.is_relative_to(r)for r in self.writes):return
        if not wr and p in self.allowed:
            a=p.as_posix();self.external[a]=self.external.get(a,0)+1;return
        if wr or p.is_relative_to(self.probe_root) or p.suffix.lower()in ('.pt','.pth','.onnx','.jpg','.jpeg','.png','.pkl','.safetensors','.zip'):
            self.denied.append(p.name);raise PermissionError('disallowed source '+p.name)
def request(a):
    if not a or a==['plan']:return None
    require(len(a)==2 and a[0]in STEPS and len(a[1])==64 and all(c in 'abcdef0123456789'for c in a[1]),'one valid step and code seal')
    return STEPS.index(a[0]),a[1]
def ready(i,seal):
    require(d.lockcode()==seal and read(SEAL)['frozen']==info(Y/'rules/frozen.json'),'code and rule seal')
    require(not (Y/'COMPLETED').exists()and not (U/'09_final.json').exists(),'completed')
    previous=None
    for j in range(i):
        r,h=d.receipt(j)
        require(r['previous']==previous and not r['access']['denied'],'previous linkage')
        d.verify(Y,r['files']);previous=h
    require(all(not(Y/f).exists()for f in FLAGS[i:]),'prior completion')
    return previous
def main(argv=None):
    a=request(sys.argv[1:] if argv is None else argv)
    cfg=d.config()
    if a is None:
        print('PLAN ONLY',ID,cfg['expected'],STEPS,'fresh retrieval, refit, selection disabled')
        return
    i,seal=a;phase=STEPS[i];start=time.perf_counter()
    env=d.env()
    require(env['packages']==d.locked_inputs()['env']['packages'],'unchanged environment')
    prev=ready(i,seal);path=Y/'checks'/(phase+'.entered.json')
    require(not path.exists(),'step entered previously')
    with threadpool_limits(limits=1,user_api='blas'):
        gate=FileGate(phase)
        sys.addaudithook(gate)
        entry=write(path,dict(at=d.now(),stage=phase,code=seal,previous=prev,preseal=PRE,env=env))
        try:
            log(phase,0,1,'entered CPU-only kernel PID '+str(env['pid']))
            paths,metrics=PHASES[i](cfg)
            require(not gate.denied and (i==0 or not gate.external) and ready(i,seal)==prev,'execution boundary')
            files=d.listing([path,*paths])
            receipt=dict(status='PASS',phase=phase,at=d.now(),id=ID,preseal=PRE,code=seal,previous=prev,entry=entry,
                access=dict(denied=gate.denied,prior_F_opens=gate.external,app_level=True),env=env,metrics=metrics,
                files=files,elapsed_s=round(time.perf_counter()-start,4))
            pin=write(Y/'checks'/(phase+'.json'),receipt)
            add(Y/FLAGS[i],pin)
            write(U/f'0{i+4}_{phase}.json',dict(status='PASS',phase=phase,pin=pin,previous=prev,at=receipt['at'],
                elapsed_s=receipt['elapsed_s'],next=STEPS[i+1]if i+1<len(STEPS)else 'documentation and final verification only'))
            log(phase,1,1,'PASS '+pin+' elapsed='+str(receipt['elapsed_s']))
        except Exception as err:
            write(U/f'0{i+4}_{phase}_HOLD.json',dict(status='HOLD',phase=phase,at=d.now(),error=type(err).__name__,
                trace=traceback.format_exc()[-2500:],previous=prev,entry=entry,blocked=gate.denied))
            raise
if __name__=='__main__':main()
