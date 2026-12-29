"""Entry point is dry by default. Each phase consumes a fixed content digest."""
from . import common as x
from . import calibrate,apply,audit,summaries
from .common import require,PRE,U,Y,read,now
from threadpoolctl import threadpool_limits
import sys,time
PHASES=dict(inner=calibrate.inner,safety=calibrate.safety,evaluate=apply.evaluate,matched=apply.matched,
            summary=summaries.aggregate,audit=audit.audit)
def request(args):
    if not args or args==['plan']:return None
    require(len(args)==2 and args[0] in PHASES and len(args[1])==64 and all(c in '0123456789abcdef'for c in args[1]),'one phase and SHA-256 required')
    return tuple(args)
def main(args=None):
    arg=request(sys.argv[1:] if args is None else args)
    if arg is None:
        v=x.cfg_check()
        print('PLAN ONLY',x.ID,v['primary'],'one held entry, after FROZEN. Order:',','.join(PHASES))
        return
    stage,seal=arg;then=time.monotonic()
    env=x.env()
    with threadpool_limits(limits=1,user_api='blas'):
        ac=x.Access(stage).install()
        try:
            z=x.cfg_check()
            require(x.code_check()==seal and read(U/'02_provenance.json')['env']['libraries']==env['libraries'],'execution seal')
            require(not (Y/'COMPLETED').exists(),'immutable completion')
            print(stage,'start',now(),'PID',env['pid'],flush=True)
            PHASES[stage](z,env,ac,seal,then)
            require(x.code_check()==seal and x.env()['cuda_initialized'] is False,'exit check')
        except Exception:
            if not (U/'support_manifest.json').exists():x.exception(stage)
            raise
if __name__=='__main__':main()
