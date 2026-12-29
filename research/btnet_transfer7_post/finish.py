"""Statistics-only continuation after the recorded size assertion. No prior inputs."""
import sys,time,traceback
from pathlib import Path
from threadpoolctl import threadpool_limits
from research.btnet_transfer7 import common as d,run
from research.btnet_transfer7.common import require,read,sha,now,write,U,Y,PRE,SEAL,STEPS,FLAGS,log
from . import stats,audit

SOURCE=Path(__file__).resolve().parent
AMEND=U/'08_recovery_seal.json'
TEST=d.H/'tests/research/test_btnet_transfer7_post.py'
BASE='205ad5deea2369277ee82e3a352bbd8909cc45a0b4c44dbf72f41dad4c0f9c98'
def snapshot():
    return d.listing([*SOURCE.glob('*.py'),TEST],d.H)
def equivalence():
    for file in ('stats.py','audit.py'):
        x=(d.PKG/file).read_text('utf8')
        require(x.count('294')==1,'only the affected cardinality')
        x=x.replace('294','300')
        for mod in ('common','events','methods'):
            x=x.replace('from .'+mod+' import','from research.btnet_transfer7.'+mod+' import')
        require(x==(SOURCE/file).read_text('utf8'),'only count and import location may change')
    require(d.lockcode()==BASE,'original unchanged')
    return True
def amendment(token):
    require(sha(AMEND)==token,'amendment pin')
    a=read(AMEND)
    require(a['code']==snapshot()and a['original']==BASE and a['status']=='SEALED'and a['check']==300,'amendment')
    d.verify(U,a['support'])
    require(a['failed_entry']==sha(Y/'checks/inference_stats.entered.json'),'prior attempt')
    equivalence()
def parse(args):
    if not args or args==['plan']:return None
    require(len(args)==2 and args[0]in STEPS[4:] and len(args[1])==64,'only uncommitted statistics and audit')
    return STEPS.index(args[0]),args[1]
def main():
    args=parse(sys.argv[1:])
    if args is None:
        equivalence()
        print('PLAN ONLY. Count 300 verified. No official inputs or previous decision phase.')
        return
    i,token=args
    start=time.perf_counter();env=d.env();cfg=d.config()
    amendment(token);prev=run.ready(i,BASE)
    require(env['packages']==d.locked_inputs()['env']['packages'],'same software')
    if i==5:require(d.receipt(4)[0]['amendment']==token,'statistics pin')
    phase=STEPS[i];path=Y/'checks'/(phase+'.post.entered.json')
    require(not path.exists(),'entry exists')
    with threadpool_limits(limits=1,user_api='blas'):
        gate=run.FileGate(phase)
        require(not gate.allowed,'no prior official source')
        sys.addaudithook(gate)
        entry=write(path,dict(at=now(),stage=phase,code=BASE,amendment=token,previous=prev,preseal=PRE,env=env))
        try:
            log(phase,0,1,'post-check '+str(env['pid']))
            paths,metrics=(stats.inference_stats if i==4 else audit.audit)(cfg)
            amendment(token)
            require(run.ready(i,BASE)==prev and not gate.denied and not gate.external,'sealed phase')
            files=d.listing([path,*paths]+([Y/'checks/inference_stats.entered.json']if i==4 else []))
            result=dict(status='PASS',at=now(),id=d.ID,preseal=PRE,phase=phase,code=BASE,amendment=token,previous=prev,
                entry=entry,env=env,access=dict(denied=gate.denied,prior_F_opens=gate.external,app_level=True),
                metrics=metrics,files=files,elapsed_s=round(time.perf_counter()-start,4))
            pin=write(Y/'checks'/(phase+'.json'),result)
            d.add(Y/FLAGS[i],pin)
            write(U/f'0{i+4}_{phase}.json',dict(status='PASS',phase=phase,pin=pin,previous=prev,at=result['at'],
                  amendment=token,elapsed_s=result['elapsed_s'],next='audit'if i==4 else 'documentation and final verification only'))
            log(phase,1,1,'PASS '+pin+' elapsed='+str(result['elapsed_s']))
        except Exception as err:
            write(U/f'0{i+4}_{phase}_post_HOLD.json',dict(status='HOLD',phase=phase,at=now(),error=type(err).__name__,
                trace=traceback.format_exc()[-2200:],previous=prev,entry=entry,blocked=gate.denied))
            raise
if __name__=='__main__':main()
