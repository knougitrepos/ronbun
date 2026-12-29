"""Host supervisor. One WSL guest per model/route. Existing G2 children own the time and memory watchdogs."""
import sys
import subprocess
import time
import json
import shutil
from . import contract as c
from .contract import need, log, now, pin, sha, get, put
from .runtime import INPUT_HASH
from .guest import DRY_HASH

WSL=["wsl.exe","--distribution","Ubuntu","--exec","/usr/bin/python3.12","-I","-B","-S","-u"]
GUEST="/mnt/c/ronbun/research/btnet_tinyface_eval/guest.py"
ALLOW=("checking_isolation","g2_pins_pass","cpu_handoff_pass","source_bound","reference_pass","progress","done")
INFER=("__init__.py","contract.py","preflight.py","handoff.py","runtime.py","pixels.py","guest.py","launch.py")


def source_pins():
    return {k:sha(c.HERE/k)for k in INFER}


def windows_checks():
    cfg=c.auth()
    need(c.WIN and sys.flags.dont_write_bytecode and sys.version_info[:2]==(3,11),"launcher")
    pre=get(pin(c.REC/"inputs.json",INPUT_HASH))
    dry=get(pin(c.REC/"dry.json",DRY_HASH))
    for d,key in ((pre,"code"),(dry,"scripts")):
        need(d["status"]=="PASS" and d["id"]==c.ID,"prior gate")
        for k,v in d[key].items():
            pin(c.HERE/k,v)
    for fam in c.FAMS:pin(c.book(fam),c.BOOK[fam])
    need(shutil.disk_usage(c.OUT).free>=cfg["gates"]["disk_free_gib"]*2**30,"local scratch")
    need("torch" not in sys.modules and not any(c.REC.glob("*.failed.json")),"pre-existing failure")
    return cfg


def launch(case,fam,r,smoke,limit,sources,seal):
    from research.btnet_boundary.source import peer
    import numpy as np
    need(not any(c.REC.glob(case+".*")) and not (c.PRIVATE/(case+".npy")).exists(),"no replays")
    t=time.monotonic()
    mono=float(subprocess.check_output(WSL+["-c","import time; print(time.monotonic())"],timeout=45).decode().strip())
    status=peer(limit)
    need(status["ok"],"GPU peer conflict, heat, driver, memory or load")
    ticket=dict(id=c.ID,status="PASS",case=case,family=fam,branch=r,smoke=smoke,kst=now(),scripts=sources,
                peer=status,guest_monotonic=mono,smoke_seal=seal,raw_retention=False)
    ticket_hash=put(c.REC/(case+".ticket.json"),ticket)
    args=WSL+[GUEST,case,ticket_hash,"tinyface-local-only"]
    events=[]
    with (c.REC/(case+".stderr.log")).open("xb")as err,(c.REC/(case+".progress.jsonl")).open("x",encoding="utf8",newline="\n")as out:
        with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=err)as proc:
            put(c.REC/(case+".launch.json"),dict(kst=now(),pid=proc.pid,args=args))
            log("launch",case=case,pid=proc.pid,free=status["free_mib"],temp=status["temperature"])
            for line in proc.stdout:
                ev=json.loads(line)
                need(ev["case"]==case and ev["stage"]in ALLOW,"unknown event")
                ev["host_kst"]=now()
                events.append(ev)
                out.write(json.dumps(ev,ensure_ascii=True,allow_nan=False)+"\n")
                out.flush()
                if ev["stage"]!="source_bound":
                    print(ev["host_kst"],case,ev["stage"],{k:ev[k] for k in ("n","total","rate","eta_stream_s","elapsed","unit_l2","peak") if k in ev},flush=True)
            code=proc.wait()
    need(code==0 and events and events[-1]["stage"]=="done","stopped worker, see local restricted stderr")
    rx=pin(c.REC/(case+".gpu.json"),events[-1]["sha"])
    proof=get(rx)
    need(proof["ticket"]==ticket_hash and proof["id"]==c.ID and proof["case"]==case and proof["status"]=="PASS"
         and proof["repeat_bit_exact"] and proof["no_supervisor_torch"] and proof["cpu_and_gpu_roots_empty"]
         and proof["metadata_denials"]==3 and proof["broker_closed"] and proof["cuda_available"]
         and proof["network_and_readonly_checked"] and proof["verified_pre_post"]==(475 if r==112 else 469)
         and proof["images"]==(2 if smoke else c.SIZE[r]) and source_pins()==sources,"worker validation")
    feat=np.load(pin(c.PRIVATE/(case+".npy"),proof["sha256"]),allow_pickle=False,mmap_mode="r")
    need(feat.shape==(proof["images"],512) and feat.dtype==np.float32 and np.isfinite(feat).all(),"host output validation")
    del feat
    return dict(receipt=sha(rx),output=proof["sha256"],pixels=proof["pixels_sha256"],order=proof["order_hash"],
                images=proof["images"],ms_gpu=proof["gpu_ms"],wall_s=time.monotonic()-t,guest_s=proof["elapsed"],
                reserved_B=proof["peak_reserved"],pre_peer=status,events=len(events),relative=proof["synthetic"]["relative_l2"],
                unit=proof["synthetic"]["unit_l2"],smoke_agreement=proof.get("pilot_agreement"))


def run(stage,expected):
    cfg=windows_checks()
    sources=source_pins()
    spec=get(pin(c.DOC/"03_inference_spec.json",expected))
    need(spec["code"]==sources and spec["id"]==c.ID and spec["dry"]==DRY_HASH and spec["inputs"]==INPUT_HASH,"code freeze")
    need(stage in ("smoke","full") and not (c.REC/(stage+".json")).exists(),"stage request")
    smoke=stage=="smoke"
    seal=None
    if not smoke:
        seal=sha(c.REC/"smoke.json")
        a=get(c.REC/"smoke.json")
        need(a["status"]=="PASS" and a["spec"]==expected and a["id"]==c.ID and a["completed"]==8 and
             a["images"]==16 and a["scripts"]==sources,"smoke required")
        for k,v in a["cases"].items():
            pin(c.REC/(k+".gpu.json"),v["receipt"])
            pin(c.PRIVATE/(k+".npy"),v["output"])
    start=time.monotonic()
    began=now()
    cases={}
    for fam in c.FAMS:
        for r in c.BRANCHES:
            case=c.cc(fam,r,smoke)
            c.auth()
            rec=launch(case,fam,r,smoke,cfg["gates"],sources,seal)
            if fam==c.FAMS[1]:
                first=cases[c.cc(c.FAMS[0],r,smoke)]
                need(rec["pixels"]==first["pixels"] and rec["order"]==first["order"]
                     and rec["output"]!=first["output"],"cross-model input or checkpoint mismatch")
            cases[case]=rec
            put(c.REC/(case+".verified.json"),rec)
            log("branch_verified",case=case,completed=len(cases),seconds=round(time.monotonic()-start,2))
    total=sum(x["images"]for x in cases.values())
    need(total==(16 if smoke else 2*c.N) and len(cases)==8 and "torch" not in sys.modules,"total")
    audit=dict(status="PASS",stage=stage,id=c.ID,start=began,end=now(),elapsed_s=time.monotonic()-start,
        cases=cases,spec=expected,scripts=sources,completed=8,images=total,unique_rows=total//2,smoke_seal=seal,KEEP_RAW_RESULTS=False)
    h=put(c.REC/(stage+".json"),audit)
    log("stage_verified",name=stage,sha256=h,wall_s=round(audit["elapsed_s"],3),n=total)


if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1] not in ("smoke","full"):
        raise SystemExit("explicit stage and approved run-spec hash required")
    try:
        run(sys.argv[1],sys.argv[2])
    except Exception as exc:
        if not (c.OUT/"HOLD.json").exists() and not (c.OUT/"COMPLETED").exists():
            put(c.OUT/"HOLD.json",dict(stage=sys.argv[1],time=now(),state="HOLD",error=type(exc).__name__,description=str(exc)[:160]))
        raise
