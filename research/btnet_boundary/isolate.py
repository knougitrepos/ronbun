"""Single-case WSL coordinator, invoked by the stage runner with a pinned, short-lived ticket."""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parent
if __name__=="__main__":
    if (sys.platform!="linux" or not sys.flags.isolated or not sys.flags.no_site or
        not sys.flags.dont_write_bytecode or sys.flags.optimize or len(sys.argv)!=5):
        raise SystemExit("Run only via the Windows boundary supervisor")
    sys.path.insert(0,str(ROOT))
    import contract as c
else:
    from . import contract as c


def emit(stage,**data):
    print(json.dumps({"time":c.now(),"stage":stage,**data},separators=(",",":"),allow_nan=False),flush=True)


def gate(run,case,ticket_hash):
    cfg=c.config()
    ticket=c.read(c.pin(run/"checks"/(case+".ticket.json"),ticket_hash))
    meta=c.read(c.pin(run/"checks/prepare.json",ticket["prepared"]))
    c.need(ticket["case"]==case and meta["status"]=="PASS" and ticket["run"]==run.name and
           ticket["configuration"]==c.CONF_HASH and ticket["protocol"]==c.PLAN_HASH and
           ticket["scripts"]==c.code_hashes()==meta["scripts"],"ticket drift")
    peer=ticket["peer"]
    # The guest wall clock can differ from the Windows clock. Use a guest timestamp
    # taken just *before* nvidia-smi for the expiry, recording both clock readings.
    age=time.monotonic()-ticket["wsl_monotonic_before_peer"]
    lim=cfg["gates"]
    c.need(0<=age<130 and peer["ok"] and peer["device"]==lim["device"]
           and peer["free_mib"]>=lim["available_mib"] and not peer["other_python_or_peer"],"peer gate")
    fam,r=next((f,b) for f,b in cfg["cases"] if f+str(b)==case)
    c.need(not (run/"private"/(case+".npy")).exists() and not (run/"checks"/(case+".gpu.json")).exists(),"exclusive stage")
    return cfg,meta,fam,r,age


def trust(cfg,fam,r):
    pins=cfg["pins"]
    current=c.read(c.pin(c.TR/"07_stage2_final.json",pins["transfer"]))
    info=c.read(c.pin(c.TR/"06_stage2_summary_02.json",pins["summary"]))
    c.need(current["g2_gpu_transfer_technical_ready"] and current["cases_verified"]==8
           and current["classifier_members_opened"]==0 and current["summary_sha256"]==pins["summary"],
           "missing trusted transfer")
    c.pin(c.TR/"transfer_policy.py",pins["transfer_policy"])
    for file,d in info["own_scripts"].items():
        c.pin(c.TR/file,d)
    name,=[s for s in info["case_receipts"] if s.endswith(f"_{fam}_{r}.json")]
    expected=c.read(c.pin(c.TR/name,info["case_receipts"][name]))
    c.need(expected["case"]==[fam,r] and expected["tensor_count"]==469 and
           expected["classifier_members_opened"]==0 and expected["gpu_repeat_bit_exact"],"wrong G2 case")
    c.pin(c.SUP/"survface_fr_20261222_v1/BTNet_source.zip",pins["official_backbone_zip"])
    c.pin(c.GPU,pins["wsl_runner"])
    sys.path.insert(0,str(c.TR))
    import transfer_policy as tp
    upstream=tp.check_upstream_pins()
    roots=tp.ensure_wsl_roots()
    verified=tp.check_runtime_and_drivers()
    c.need(verified==info["runtime"],"runtime or driver changed")
    sys.path.insert(0,str(tp.G1_BASE))
    import static_check as sc
    c.pin(Path(sc.__file__),tp.UPSTREAM_PINS[tp.G1_BASE.name+"/static_check.py"])
    arch=tp.read_json(tp.G1_BASE/"static.json")["pins"][fam]
    checked=sc.verify_outer(arch)
    c.need(not checked.is_symlink() and list(tp.load_trusted_binding((fam,r)))==expected["binding"],"member binding")
    spec=importlib.util.spec_from_file_location("locked_stream",c.GPU)
    runner=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.ensure_cpu_root_ready()
    runner.ensure_campaign_gpu_root()
    c.need("torch" not in sys.modules, "supervisor torch")
    return runner,expected,dict(roots=roots,driver=verified,upstream=len(upstream),archive=arch["sha256"],
                                member=expected["member_sha256"],member_size=expected["member_size"])


def check_cpu(meta,audit,expected,binding):
    c.need(list(binding)==expected["binding"] and meta["tensor_count"]==469 and
           meta["bit_exact_cpu"] and meta["state_restored_equal"] and meta["external_weights"]==1 and
           all(meta[k]==expected[k] for k in ("frame_sha256","per_key_root","input_sha256",
               "cpu_raw_sha256","cpu_converted_sha256","total_bytes")), "G2 data-only handoff mismatch")
    usage=audit["end_audit"]["resource_usage"]
    c.need(audit["end_audit"]["limits_rechecked"]==audit["isolation"]["sealed"]
           and usage["peak_kib"]<4*1024**2 and not audit["watcher_alive"] and audit["returncode"]==0,
           "isolated CPU post-check")
    return dict(tensors=469,frame=meta["frame_sha256"],per_key=meta["per_key_root"],
                cpu_output_sha256=meta["cpu_raw_sha256"],sealed_ok=True,peak_kib=usage["peak_kib"],
                elapsed=audit["elapsed_s"],torch="2.16.0+cpu",weights_only=True)


def main():
    start=time.monotonic()
    run=c.outdir(sys.argv[1])
    case=sys.argv[2]
    c.need(case in ("FT14","FT28","Parent14","Parent28") and sys.argv[4]=="approved-boundary-only","invalid case")
    cfg,prior,fam,r,age=gate(run,case,sys.argv[3])
    limits=cfg["gates"]
    emit("checking_isolation",case=case,pid=os.getpid(),peer_age_s=age)
    runner,expected,proof=trust(cfg,fam,r)
    proof["peer_age_s"]=age
    picked,plan,scope=c.boundary_plan(cfg)
    c.need(scope==prior["result"]["selection"] and c.TRAIN.resolve()==c.TRAIN,"roster/source drift")
    emit("preflight_pass",case=case,source=len(picked),elapsed=round(time.monotonic()-start,2))
    meta,frame,cpu,binding,xref,wire=runner.load_real_branch_via_cpu_worker(fam,r)
    proof["cpu"]=check_cpu(meta,cpu,expected,binding)
    c.need(c.digest(xref)==expected["input_sha256"] and len(xref)==2*3*r*r*4,"reference input mismatch")
    emit("restricted_cpu_pass",case=case,tensors=469,elapsed=round(time.monotonic()-start,2))
    sys.path.extend(["/usr/lib/python3/dist-packages","/usr/local/lib/python3.12/dist-packages"])
    import numpy as np
    from PIL import Image
    import pixels
    c.need(np.__version__=="1.26.4" and Image.__version__=="12.2.0","decode stack mismatch")
    proof.update(pillow=Image.__version__,numpy=np.__version__)
    proof["actual"]=dict(gpu=limits["device"],torch=limits["torch_wsl"],cudnn=limits["cudnn"],
                         required_fp32=True,gpu_available_check="guarded by pinned G5 runner")
    proof["roster"]=scope["input_sha256"]
    result=np.empty((len(picked),512),dtype="<f4")
    visited=np.zeros(len(picked),dtype=np.int16)
    progress={"batches":0,"real":0,"decode_s":0.0,"ref":False}
    pad=np.frombuffer(xref,dtype="<f4",count=3*r*r).reshape(3,r,r)
    preprocess_hash=hashlib.sha256()

    def one(index):
        v=picked[index]
        content=pixels.restricted_file(c.TRAIN,c.valid_path(v["relative_path"]),limits["max_member_bytes"])
        return pixels.decode(content,v,r)

    def feed():
        yield 2,xref
        c.need(progress["ref"] and progress["batches"]==1,"cannot release pixels before CPU-vs-GPU check")
        with ThreadPoolExecutor(max_workers=4) as pool:
            for n,mapping in plan:
                t=time.monotonic()
                arr=np.broadcast_to(pad,(n,3,r,r)).copy()
                ids=[i for _,i in mapping]
                for (slot,i),raw in zip(mapping,pool.map(one,ids),strict=True):
                    arr[slot]=raw
                    preprocess_hash.update(i.to_bytes(4,"little"))
                    preprocess_hash.update(raw.tobytes())
                progress["decode_s"]+=time.monotonic()-t
                yield n,arr.tobytes()

    def harvest(n,out):
        batch=progress["batches"]
        if batch==0:
            c.need(n==2,"missing reference")
            proof["synthetic"]=pixels.synthetic_agreement(meta["cpu_raw_hex"],out,limits["cpu_gpu_rel_unit"])
            progress["ref"]=True
            emit("gpu_reference_pass",case=case,**proof["synthetic"])
        else:
            wanted,mapping=plan[batch-1]
            c.need(n==wanted and progress["ref"],"returned batch mismatch")
            full=np.frombuffer(out,dtype="<f4").reshape(n,512)
            for slot,i in mapping:
                c.need(visited[i]==0,"repeat slot")
                result[i]=full[slot]
                visited[i]+=1
            progress["real"]+=len(mapping)
            if batch in (1,90,180,270,len(plan)):
                emit("batches",case=case,done=batch,total=len(plan),images=progress["real"],
                     target=len(picked),elapsed=round(time.monotonic()-start,2))
        progress["batches"]+=1

    rec=runner.run_campaign_branch_stream(binding=binding,frame=frame,source=wire,
        expected_frame_sha256=expected["frame_sha256"],expected_per_key_root=expected["per_key_root"],
        batches_iter=feed(),on_batch_output=harvest,memory_fraction=limits["mem_fraction"],
        max_reserved_bytes=limits["gpu_reserved_max"],rlimit_cpu=limits["cpu_rlimit"],wall_s=limits["wall_gpu"],
        max_batch_size=200,repeat_check_first_batch=True)
    del frame
    if rec["status"]!="PASS":
        # Only a local restricted record contains diagnostic exception text. Never emit a path to a subject.
        c.write(run/"checks"/(case+".abort.json"),dict(time=c.now(),progress=progress,
                    failure=rec.get("failure"),stderr=rec.get("stderr","")[-1200:],status="HOLD"))
        raise RuntimeError("restricted stream failed")
    done=rec["done"]
    c.need(rec["metadata_guard_closed_before_seal"] and rec["cpuinfo_hidden_notice"] and
           rec["gpu_root_empty"] and not rec["watcher_alive"] and not rec["broker_alive"] and
           rec["returncode"]==0 and done["repeat_exact"] and
           done["verified_keys_pre"]==done["verified_keys_post"]==469 and
           done["peak_reserved"]<=limits["gpu_reserved_max"] and
           done["total_batches"]==progress["batches"]==1+len(plan) and
           done["total_images"]==2+sum(n for n,m in plan),"GPU completion checks")
    c.need(progress["real"]==len(picked) and (visited==1).all() and np.isfinite(result).all() and
           (np.linalg.norm(result.astype(np.float64),axis=1)>1.e-12).all(),"real output checks")
    c.need("torch" not in sys.modules and c.code_hashes()==prior["scripts"],"coordinator source drift")
    proof.update(process_id=rec["launch_pid"],gpu_ms=done["synchronized_branch_ms"],
                 peak_reserved=done["peak_reserved"],peak_allocated=done["peak_allocated"],peak_kib=done["peak_kib"],
                 actual_batches=done["total_batches"]-1,actual_inputs=len(result),
                 pads=done["total_images"]-2-len(picked),slots=scope["slots_sha256"],
                 ordered_pixels_hash=preprocess_hash.hexdigest(),audit_pre_post_keys=[469,469],
                 gpu_repeat=done["repeat_exact"],gpu_s=rec["seconds"],decode_s=progress["decode_s"],
                 broker_closed=True,cpu_root_empty=not list(runner.G2_CPU_ROOT.iterdir()),gpu_root_empty=True,
                 network_and_readonly_checks=True,denied_calls=3,limits=rec["limits"],no_supervisor_torch=True)
    c.need(proof["cpu_root_empty"],"CPU mount residue")
    dest=run/"private"/(case+".npy")
    with dest.open("xb") as f:
        np.save(f,result,allow_pickle=False)
    proof.update(case=case,shape=list(result.shape),dtype=str(result.dtype),sha256=c.sha(dest),
                 elapsed=time.monotonic()-start,end=c.now(),status="PASS")
    c.write(run/"checks"/(case+".gpu.json"),proof)
    emit("gpu_done",case=case,elapsed=round(proof["elapsed"],2),images=len(result),vram=done["peak_reserved"])


if __name__=="__main__":
    main()
