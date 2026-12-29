"""Explicit one-stage CLI. The default action only prints the frozen plan."""
import os
import sys
import argparse
import time
import traceback
import platform
from importlib.metadata import version
from pathlib import Path
from . import contract as c


def verify_previous(run, stage):
    idx=c.STAGES.index(stage)
    prev=None
    files={}
    for name in c.STAGES[:idx]:
        path=run/"checks"/(name+".json")
        data=c.read(path)
        c.require(data["stage"]==name and data["previous"]==prev and data["status"]=="PASS" and
                  data["config"]==c.CONFIG_PIN and data["protocol"]==c.PROTOCOL_PIN,"stage sequence")
        for key,digest in data["artifacts"].items():
            c.require(key not in files,"overwrite across stages")
            files[key]=digest
        for key,digest in data["code"].items():
            c.check_file(c.PKG/key,digest)
        prev=c.sha(path)
    for k,pin in files.items():
        c.check_file(run/k,pin)
    return prev


def dispatch(stage,run,cfg):
    if stage=="preflight":
        pins=c.source_pins(cfg)
        c.write(run/"checks/source_hashes.json",pins)
        c.write(run/"checks/parameters.json",cfg)
        info=c.roster(run,cfg)
        return dict(**info,input_count=len(pins),source_G2_snapshot=c.read(c.G2/"run_manifest.json")["G2"],
                    authority="local academic reuse only; institutional determination and lineage unverified")
    if stage in c.SCOPES:
        from .scores import retrieve
        return retrieve(run,cfg,stage)
    if stage=="selection":
        from .allocation import select
        return select(run,cfg)
    if stage=="freeze":
        from .guard import calibrate
        return calibrate(run,cfg)
    if stage in ("fixed","matched"):
        from .evaluate import evaluate
        return evaluate(run,cfg,stage)
    if stage=="audit":
        from .audit import verify
        return verify(run,cfg)
    raise ValueError("unknown stage")


def sources():
    return {p.name:c.sha(p) for p in sorted(c.PKG.glob("*.py"))}


def snapshot(run):
    return {p.relative_to(run).as_posix():p for p in run.rglob("*") if p.is_file()}


def advance(stage,run,cfg):
    protocol=c.mark(run,cfg)
    c.check_file(protocol,c.PROTOCOL_PIN)
    c.require(all(os.environ.get(k)=="1" for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"))
              and os.environ.get("CUDA_VISIBLE_DEVICES")=="","fixed CPU process required")
    if stage=="preflight":
        run.mkdir(exist_ok=False)
        for name in ("checks","private","summary","rules"):
            (run/name).mkdir()
    c.require(not (run/"COMPLETED").exists() and not (run/"run_manifest.json").exists(),"sealed")
    log=run/"checks"
    begin=log/(stage+".begin.json")
    c.require(not begin.exists() and not list(log.glob("*.failed.json")),"prior attempt; keep immutable")
    prev=verify_previous(run,stage)
    before=snapshot(run)
    code=sources()
    start=time.monotonic()
    info=dict(run_id=run.name,stage=stage,began=c.now(),protocol=c.PROTOCOL_PIN,config=c.CONFIG_PIN,code=code,
              previous=prev,keep_raw_results=cfg["keep_raw_results"],repo=c.git_state(),pid=os.getpid(),
              python=sys.executable,python_version=platform.python_version(),
              packages={k:version(k) for k in ("numpy","torch","scipy","threadpoolctl")})
    c.write(begin,info)
    print(info["began"],stage,"START",info["pid"],flush=True)
    try:
        if stage!="preflight":
            # Only checksum immutable binary inputs; no observations or targets are used here.
            for path,h in c.read(log/"source_hashes.json").items():
                c.check_file(Path(path),h)
        result=dispatch(stage,run,cfg)
        c.require(not result.get("torch_cuda_initialized",False),"unexpected GPU context")
        c.require(code==sources() and c.git_state()==info["repo"],"module or tracked state changed during stage")
        if prev: c.require(verify_previous(run,stage)==prev,"upstream stage changed")
        after=snapshot(run)
        info.update(ended=c.now(),elapsed_s=time.monotonic()-start,status="PASS",result=result,
                    artifacts={k:c.sha(p) for k,p in sorted(after.items()) if k not in before})
        digest=c.write(log/(stage+".json"),info)
        print(info["ended"],stage,"PASS",round(info["elapsed_s"],2),"s",digest,flush=True)
    except BaseException:
        c.write(log/(stage+".failed.json"),dict(time=c.now(),stage=stage,status="HOLD",
                                                 error=traceback.format_exc(limit=7)))
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["plan",*c.STAGES,"publish"],default="plan",nargs="?")
    parser.add_argument("--output-root",type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--keep-raw-results",action=argparse.BooleanOptionalAction,default=None)
    args=parser.parse_args()
    cfg=c.config()
    root=args.output_root or Path(cfg["output_root"])
    name=args.run_id or cfg["run_id"]
    c.require(name.replace("_","").isalnum() and name.startswith("btnet_np_dev_"),"run ID")
    run=root/name
    if args.keep_raw_results is not None:cfg["keep_raw_results"]=args.keep_raw_results
    c.require(name!=cfg["run_id"] or (cfg["keep_raw_results"] and root==c.POOL),"use new run_id for new settings")
    if args.stage=="plan":
        print(run,"raw",cfg["keep_raw_results"],"sequence",*c.STAGES,"publish")
        return
    if args.stage!="preflight":
        c.require(c.read(run/"checks/parameters.json")==cfg,"settings drift")
    if args.stage=="publish":
        from .publish import finish
        finish(run,cfg)
    else:
        advance(args.stage,run,cfg)


if __name__=="__main__":main()
