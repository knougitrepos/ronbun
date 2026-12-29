"""Single-use, inner-only CLI. Default mode reports the locked plan and exits."""
import sys, os, argparse, time, traceback, platform
from . import common as c
def validate_seal(seal):
    c.require(len(seal)==64 and c.sha(c.SUP/'04_code_seal.json')==seal,'unapproved code digest')
    s=c.read(c.SUP/'04_code_seal.json')
    c.require(s['new_code']==c.source_code() and s['preseal']==c.PRESEAL,'frozen code changed')
    for fn,h in s['evidence'].items():c.require(c.sha(c.SUP/fn)==h,'evidence changed '+fn)
    c.require(s['tests_passed'] and s['status']=='SEALED','testing gate')
    return s
def file_record(p):
    return {'sha256':c.sha(p),'bytes':p.stat().st_size}
def evaluate(cfg,seal):
    started=time.monotonic()
    c.bootstrap_runtime()
    validate_seal(seal)
    from . import methods as m, analysis as an
    from .preflight import verify_sources
    import torch,scipy,numpy as np,threadpoolctl
    from threadpoolctl import threadpool_limits
    ac=c.Access().install()
    c.require(not torch.cuda.is_initialized() and not os.environ['CUDA_VISIBLE_DEVICES'],'unexpected CUDA')
    mp,source=verify_sources(cfg)
    pre=c.read(c.SUP/'02_preflight.json')
    c.require(all(pre[k]==val for k,val in source.items()) and pre['status']=='PASS','prior provenance changed')
    c.require(c.sha(c.SUP/'02_folds.csv')==pre['split_sha256'],'split changed')
    versions=dict(numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,threadpoolctl=threadpoolctl.__version__)
    c.require(versions==pre['previous_versions'],'library drift')
    c.require(tuple(cfg['methods'])==m.METHODS and tuple(cfg['guards'])==m.GUARDS,'method order')
    c.require(not c.OUT.exists(),'destination already exists')
    c.OUT.mkdir(exist_ok=False)
    out=c.OUT
    for d in ['checks','rules','summary']+(['private'] if cfg['KEEP_RAW_RESULTS'] else []):(out/d).mkdir()
    begin=dict(started=c.now(),status='RUNNING',id=c.ID,pid=os.getpid(),versions=versions,exe=sys.executable,
        python=platform.python_version(),code_seal=seal,preseal=c.PRESEAL,OMP_NUM_THREADS=os.environ['OMP_NUM_THREADS'],
        KEEP_RAW_RESULTS=cfg['KEEP_RAW_RESULTS'],gpu_initialized=torch.cuda.is_initialized())
    c.write(out/'checks/begin.json',begin)
    c.log('compute',0,16,'Frozen internal 2:1:1 rotations only. No retrieval or new cohorts.',pid=os.getpid())
    uall=[];regions=[];margins=[];blocks={};done=0;secret={}
    t0=time.monotonic()
    with threadpool_limits(limits=1,user_api='blas'):
        for fam in cfg['models']:
            for pf in cfg['profiles']:
                unit=f'{fam}_{pf}';cells=[]
                u=m.inputs(fam,pf,'fit',source['inputs'])
                k=m.inputs(fam,pf,'Kd',source['inputs'])
                for sp in cfg['splits']:
                    m.split_check(sp)
                    v=sp['check'];cc=sp['temp'];name=f'{unit}_v{v}'
                    preamble=dict(family=fam,profile=pf,fold=v)
                    train_u=m.part(u,sp['fit']);train_k=m.part(k,sp['fit'])
                    learn=m.learn(train_u,train_k,cfg)
                    temp=m.part(u,[cc])
                    c.require(not np.intersect1d(temp.identity,train_u.identity).size,'temp intersects fit')
                    cal=m.calibrate(learn,temp,cfg)
                    rule_file=out/'rules'/(name+'.json')
                    frozen=c.write(rule_file,dict(sealed_at=c.now(),split=sp,key=preamble,training=learn,calibration=cal))
                    state=c.read(rule_file)
                    c.require(c.sha(rule_file)==frozen,'pre-validation freeze')
                    val_u=m.part(u,[v]);val_k=m.part(k,[v])
                    c.require(not np.intersect1d(val_u.identity,np.r_[train_u.identity,temp.identity]).size and
                        not np.intersect1d(val_k.identity,train_k.identity).size,'fit-validation overlap')
                    cell=an.heldout(preamble,state['training'],state['calibration'],val_u,val_k)
                    uall.extend(cell['rows']);regions.extend(cell['branch'])
                    margins.extend(an.margin_rows(preamble,state['training'],state['calibration']))
                    if cfg['KEEP_RAW_RESULTS']:
                        path=out/'private'/(name+'.npz')
                        with path.open('xb') as f:
                            np.savez_compressed(f,fa=np.packbits(cell['fa'],axis=1,bitorder='little'),
                                tp=np.packbits(cell['tp'],axis=1,bitorder='little'))
                        secret[path.name]=file_record(path)
                    c.table(out/'checks'/(name+'.csv'),cell['rows'])
                    c.write(out/'checks'/(name+'.json'),dict(at=c.now(),block=name,rule_sha=frozen,
                        held_U=m.qsignature(val_u),held_K=m.qsignature(val_k),rows=18,
                        counts_sha=c.sha(out/'checks'/(name+'.csv')),uses_official=False))
                    cells.append(cell)
                    done+=1
                blocks[unit]=cells
                dt=time.monotonic()-t0
                c.log('internal B',done,16,unit,wall_s=round(dt,3),seconds_left_rotations=round((16-done)*dt/done,2))
        c.require((len(uall),len(regions),len(margins))==(288,1152,96),'B dimensions')
        pooled=[];changes=[]
        for cells in blocks.values():
            o,d=an.pool(cells,cfg)
            pooled+=o;changes+=d
        c.require(len(pooled)==len(changes)==72,'pool dimensions')
        stat={r['guard']:r for r in pooled if [r[k] for k in ('family','profile','method')]==cfg['primary']}
        selected=m.adopt(stat)
        chosen=c.write(out/'checks/decision.json',dict(primary=cfg['primary'],**selected,
            rule='frozen integer criteria, no substitution by secondary results',stage3=False))
        folder=out/'summary'
        bfiles={}
        for name,data in [('B_folds',uall),('B_branches',regions),('margins',margins),('B_pooled',pooled),('B_differences',changes)]:
            path=folder/(name+'.csv');c.table(path,data)
            bfiles[path.name]={**file_record(path),'rows':len(data)}
        freeze=c.write(out/'checks/B_frozen.json',dict(at=c.now(),status='B_LOCKED',decision_sha=chosen,
            files=bfiles,private=secret,rule_hashes={p.name:c.sha(p) for p in sorted((out/'rules').glob('*.json'))},
            mask_order=[list(z) for z in an.ORDER],bitorder='little',A_read=False))
        c.log('B locked',288,288,'Paired cluster diagnostics and primary decision saved before A.')
        secondary=[r for cells in blocks.values() for cell in cells for r in an.matched(cell)]
        c.require(len(secondary)==96 and c.sha(out/'checks/B_frozen.json')==freeze,'secondary scope')
        c.table(folder/'A_inner_diagnostic.csv',secondary)
    c.require(not torch.cuda.is_initialized() and not ac.denied and ac.reads==c.INPUTS|c.META,'I/O gate')
    wall=round(time.monotonic()-started,4)
    c.write(out/'checks/compute.json',dict(end=c.now(),runtime_s=wall,started=begin,status='COMPUTED_PENDING_AUDIT',
        matrix=[4,4,6,3],B=288,pooled=72,secondary=96,B_sha=freeze,
        A_sha=c.sha(folder/'A_inner_diagnostic.csv'),io=ac.record(),cuda_initialized=False))
    c.log('compute',16,16,'Fixed-B and secondary diagnostic complete. Independent checks pending.',elapsed_s=wall)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--execute-inner',metavar='CODE_SEAL')
    arg=ap.parse_args()
    cfg=c.settings()
    if not arg.execute_inner:
        print('PLAN ONLY',c.ID,cfg['primary'],'4 rotations. No stage 3 path.')
        return
    try:evaluate(cfg,arg.execute_inner)
    except Exception:
        c.write(c.SUP/('compute_error_'+str(time.time_ns())+'.json'),dict(status='HOLD',time=c.now(),stack=traceback.format_exc()))
        raise
if __name__=='__main__':main()
