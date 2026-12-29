"""Windows supervisor. No implicit execution, no writes into the source or previous run."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

from . import contract as c
from .contract import need,read,pin,write,sha,now

WSL=["wsl.exe","--distribution","Ubuntu","--exec","/usr/bin/python3.12","-I","-B","-S","-u"]
GUEST="/mnt/c/ronbun/research/btnet_boundary/isolate.py"
PHASES=c.PHASES


def versions():
    import importlib.metadata as im
    return dict(python=sys.version,executable=sys.executable,os=platform.platform(),pid=os.getpid(),
                packages={name:im.version(name) for name in ("numpy","scipy","torch","Pillow","threadpoolctl")})


def snapshots(run):
    return {f.relative_to(run).as_posix():dict(bytes=f.stat().st_size,sha256=sha(f))
            for f in sorted(run.rglob("*")) if f.is_file()}


def review(run,phase,scripts,keep):
    """Allow a restart at the next phase only. Earlier receipts and outputs must be identical."""
    prev=None
    expected={}
    for tag in PHASES[:PHASES.index(phase)]:
        key="checks/"+tag+".json"
        f=run/key
        data=read(f)
        need(data["run_id"]==run.name and data["status"]=="PASS" and data["phase"]==tag and
             data["previous"]==prev and data["scripts"]==scripts and data["config"]==c.CONF_HASH
             and data["keep_raw_results"]==keep and data["protocol"]==c.PLAN_HASH,
             "phase history")
        need(not set(expected).intersection(data["new"]),"phase overlap")
        expected.update(data["new"])
        prev=sha(f)
        expected[key]=dict(bytes=f.stat().st_size,sha256=prev)
    need(snapshots(run)==expected,"prior run contents changed or unfinished stage")
    return prev,expected


def infer(run,cfg,case,scripts):
    from . import source,retrieve
    fam,res=next((f,r) for f,r in cfg["cases"] if f+str(r)==case)
    checks=run/"checks"
    mono=float(subprocess.check_output(WSL+["-c","import time;print(time.monotonic())"],timeout=45).decode().strip())
    peer=source.peer(cfg["gates"])
    need(peer["ok"],"GPU conflict, driver, memory or heat")
    ticket=write(checks/(case+".ticket.json"),dict(case=case,run=run.name,prepared=sha(checks/"prepare.json"),
                configuration=c.CONF_HASH,protocol=c.PLAN_HASH,scripts=scripts,peer=peer,wsl_monotonic_before_peer=mono))
    args=WSL+[GUEST,run.name,case,ticket,"approved-boundary-only"]
    write(checks/(case+".invoke.json"),dict(command=args,kst=now(),note="Single use. Reproduce via new run, not ticket reuse."))
    logged=[]
    # Both prior restricted workers own their process-specific time and memory watchdogs.
    with (checks/(case+".stderr.log")).open("xb") as err, (checks/(case+".progress.jsonl")).open("x",encoding="utf8",newline="\n") as f:
        with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=err,stdin=subprocess.DEVNULL,
                              text=True,encoding="utf8",errors="replace") as child:
            print(now(),case,"wsl PID",child.pid,flush=True)
            for line in child.stdout:
                event=json.loads(line)
                need(event["case"]==case and event["stage"] in ("checking_isolation","preflight_pass",
                   "restricted_cpu_pass","gpu_reference_pass","batches","gpu_done"),"unexpected output")
                event["windows_kst"]=now()
                logged.append(event)
                f.write(json.dumps(event,ensure_ascii=True)+"\n")
                f.flush()
                print(now(),case,event["stage"],str(event.get("done","")),str(event.get("images","")),
                      "elapsed",event.get("elapsed","-"),flush=True)
            code=child.wait()
    need(code==0 and logged and logged[-1]["stage"]=="gpu_done","worker stopped, inspect restricted log")
    rec=read(checks/(case+".gpu.json"))
    need(rec["case"]==case and rec["status"]=="PASS" and rec["actual_inputs"]==3296 and
         rec["actual_batches"]==364 and rec["pads"]==24057 and rec["slots"]==read(checks/"scope.json")["slots_sha256"]
         and rec["roster"]==read(checks/"scope.json")["input_sha256"] and
         [e["done"] for e in logged if e["stage"]=="batches"]==[1,90,180,270,364],"stream or order mismatch")
    tests=retrieve.compare_native(run,cfg,fam,res)
    print(now(),case,"G5 native",sum(x["exact_rows"] for x in tests),"/",sum(x["n"] for x in tests),
          "bit exact, max rel",max(x["relative_max"] for x in tests),flush=True)
    return dict(comparison=tests,checked_outputs=rec["actual_inputs"],pre=peer,post=source.peer(cfg["gates"]),
                status="PASS",peak_bytes=rec["peak_reserved"],guest_s=rec["elapsed"],gpu_s=rec["gpu_ms"]/1000,
                real_inputs_s=rec["actual_inputs"]/rec["elapsed"],synthetic=rec["synthetic"],events=len(logged))


def dispatch(run,cfg,phase,scripts):
    from . import source
    if phase=="prepare":
        proof=read(pin(c.SUPPORT/"02_wsl_dry.json","e4b242336850f6fe99f62005604331758a2d060daf52b0c40a1170561b2d651f"))
        result=source.prepare(run,cfg)
        need(proof["selection"]==result["selection"] and proof["actual_faces"]==0,"host-guest mismatch")
        return result
    if phase in PHASES[1:5]:
        return infer(run,cfg,phase,scripts)
    if phase=="retrieve":
        from .retrieve import retrieve
        return retrieve(run,cfg)
    if phase in ("fixed","matched"):
        from . import analysis
        return getattr(analysis,phase)(run,cfg)
    if phase=="audit":
        from .audit import audit
        return audit(run,cfg)
    if phase=="publish":
        from .publish import publish
        return publish(run,cfg)
    raise ValueError("unsupported phase")


def stage(run,cfg,phase,keep):
    from . import source
    scripts=c.code_hashes()
    git=source.git_state()
    prev,prior=review(run,phase,scripts,keep)
    checks=run/"checks"
    need(shutil.disk_usage(run).free>=cfg["gates"]["disk_free_gib"]*2**30,"free space")
    started=now()
    begin=time.monotonic()
    print(started,"START",phase,run.name,flush=True)
    header=dict(run_id=run.name,phase=phase,config=c.CONF_HASH,protocol=c.PLAN_HASH,keep_raw_results=keep,
                scripts=scripts,git=git,previous=prev,kst_started=started,command=sys.argv)
    write(checks/(phase+".begin.json"),dict(**header,host=versions(),status="START"))
    try:
        if phase in ("retrieve","fixed","matched","audit","publish"):
            for src,digest in read(checks/"input_hashes.json").items():
                pin(src,digest)
        result=dispatch(run,cfg,phase,scripts)
        need(c.config()==cfg and scripts==c.code_hashes() and git==source.git_state(),"source drift")
        contents=snapshots(run)
        need(all(contents.get(k)==v for k,v in prior.items()),"historical modification")
        new={k:v for k,v in contents.items() if k not in prior}
        end=time.monotonic()-begin
        digest=write(checks/(phase+".json"),dict(**header,result=result,status="PASS",new=new,
                                  kst_ended=now(),seconds=end))
        print(now(),"PASS",phase,round(end,2),"s",digest[:16],flush=True)
    except BaseException as exc:
        write(checks/(phase+".HOLD.json"),dict(**header,status="HOLD",error_type=type(exc).__name__,
              traceback=traceback.format_exc(),seconds=time.monotonic()-begin,kst=now()))
        raise


def finalize(run,cfg,keep):
    from . import source
    code=c.code_hashes()
    prev=None
    records=[]
    captured={}
    for p in PHASES:
        f=run/"checks"/(p+".json")
        r=read(f)
        need(r["status"]=="PASS" and r["scripts"]==code and r["previous"]==prev and
             r["phase"]==p and r["keep_raw_results"]==keep and r["run_id"]==run.name,"chain")
        prev=sha(f)
        captured.update(r["new"])
        captured["checks/"+f.name]=dict(bytes=f.stat().st_size,sha256=prev)
        records.append(dict(phase=p,seconds=r["seconds"],sha256=prev,started=r["kst_started"],end=r["kst_ended"]))
    need(captured==snapshots(run) and c.config()==cfg,"publication drift")
    raw={k:v for k,v in captured.items() if k.startswith("private/")}
    need(bool(raw) and (run/"summary/packages.json").exists(),"raw summary checkpoint")
    if not keep:
        # Only this run's registered individual arrays, after a successful audit and summary verification.
        for key,item in raw.items():
            f=run/key
            need(f.parent.resolve()==run.resolve()/"private" and f.suffix in (".npy",".npz"),"raw allowlist")
            pin(f,item["sha256"]).unlink()
            del captured[key]
        need(captured==snapshots(run),"retention drift")
    manifest=dict(schema="btnet.boundary.dev.v1",run_id=run.name,status="completed",
                  started=records[0]["started"],kst=now(),git=source.git_state(),code=code,checks=records,
                  active_s=sum(x["seconds"] for x in records),config_hash=c.CONF_HASH,protocol_hash=c.PLAN_HASH,
                  keep_raw_results=keep,private_bytes_produced=sum(x["bytes"] for x in raw.values()),
                  authority=cfg["authority"],frozen=cfg["pins"],sources=cfg["ground"],experiment=cfg["experiment"],
                  official_test=False,training=False,refit=False,bootstrap=cfg["bootstrap"],selection=cfg["selection"],
                  real_outputs=13184,fixed_rows=5376,matched_rows=896,files=captured,
                  tracked_bytes=sum(x["bytes"] for x in captured.values()))
    h=write(run/"run_manifest.json",manifest)
    with (run/"COMPLETED").open("x",encoding="ascii") as f:
        f.write(h+"\n")
    c.completed(run,h)
    print(now(),"COMPLETED",run.name,h,flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("start",choices=(*PHASES,"plan"),default="plan",nargs="?")
    parser.add_argument("--through",choices=PHASES)
    parser.add_argument("--run-id",default=c.NAME)
    parser.add_argument("--keep-raw-results",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--approved-development-only",action="store_true")
    args=parser.parse_args()
    if args.start=="plan":
        print("Plan only",PHASES,"no execution. See HOW_TO_READ.md")
        return
    need(args.approved_development_only and c.WIN and sys.version_info[:2]==(3,11) and
         not sys.flags.optimize and sys.flags.dont_write_bytecode and "torch" not in sys.modules,
         "explicit development approval and Windows Python 3.11 -B required")
    os.environ.update(CUDA_VISIBLE_DEVICES="",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    cfg=c.config()
    run=c.outdir(args.run_id)
    keep=cfg["keep_raw_results"] if args.keep_raw_results is None else args.keep_raw_results
    begin,end=PHASES.index(args.start),PHASES.index(args.through or args.start)
    need(begin<=end,"phase order")
    if not begin:
        run.mkdir(exist_ok=False)
        for name in ("checks","private","summary"):
            (run/name).mkdir()
    need(run.exists() and not (run/"run_manifest.json").exists() and not (run/"COMPLETED").exists()
         and all((run/q).is_dir() and (run/q).resolve().parent==run.resolve() and not (run/q).is_symlink()
                 for q in ("checks","private","summary")),"exclusive new or validated partial run only")
    for phase in PHASES[begin:end+1]:
        stage(run,cfg,phase,keep)
    if end==len(PHASES)-1:
        finalize(run,cfg,keep)


if __name__=="__main__":
    main()
