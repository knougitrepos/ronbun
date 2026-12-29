"""One authorized TinyFace case, using the unchanged G2/G5 restricted loader and CUDA stream."""
import hashlib
import io
import os
from pathlib import Path
import sys
import time
import zipfile

if __name__=="__main__":
    if (sys.platform!="linux" or not sys.flags.isolated or not sys.flags.no_site or
        not sys.flags.dont_write_bytecode or sys.flags.optimize or len(sys.argv)!=4):
        raise SystemExit("requires Windows launcher")
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import contract as c
    import handoff
    import pixels
    from runtime import INPUT_HASH
    from contract import need, get, pin, digest, log

DRY_HASH="af0032ed0c04a61403da2225c0f289ea2f6651d994f88a7ab78c08665378529b"


def bind():
    need(sys.argv[3]=="tinyface-local-only","authorization token")
    case=sys.argv[1]
    need(case in [c.cc(f,r,s) for f in c.FAMS for r in c.BRANCHES for s in (True,False)],"case")
    cfg=c.auth()
    info=get(pin(c.REC/"inputs.json",INPUT_HASH))
    prev=get(pin(c.REC/"dry.json",DRY_HASH))
    ticket=get(pin(c.REC/(case+".ticket.json"),sys.argv[2]))
    for bundle in (info,prev,ticket):
        need(bundle["status"]=="PASS" and bundle["id"]==c.ID,"upstream")
    for name,key in ticket["scripts"].items():
        pin(c.HERE/name,key)
    need(all(ticket["scripts"].get(k)==v for k,v in prev["scripts"].items()),"runtime changed")
    limits=cfg["gates"]
    peer=ticket["peer"]
    age=time.monotonic()-ticket["guest_monotonic"]
    need(0<=age<130 and peer["ok"] and not peer["other_python_or_peer"] and
         peer["device"]==limits["device"] and peer["driver"]==limits["driver"] and peer["cap"]==limits["compute"]
         and peer["free_mib"]>=limits["available_mib"] and peer["temperature"]<limits["temperature_lt"]
         and peer["util"]<limits["util_lt"],"peer gate failed")
    fam,r,smoke=ticket["family"],ticket["branch"],ticket["smoke"]
    need(case==ticket["case"]==c.cc(fam,r,smoke) and info["images"]["test_hashes_verified"]==c.N,"case binding")
    if not smoke:
        review=get(pin(c.REC/"smoke.json",ticket["smoke_seal"]))
        need(review["status"]=="PASS" and review["completed"]==8 and review["id"]==c.ID,"smoke prerequisite")
    for path in (c.PRIVATE/(case+".npy"),c.REC/(case+".gpu.json"),c.REC/(case+".failed.json")):
        need(not path.exists(),"duplicate invocation")
    return cfg,info,ticket,age


def main():
    start=time.monotonic()
    cfg,info,ticket,age=bind()
    case,fam,r,smoke=(ticket[k] for k in ("case","family","branch","smoke"))
    limits=cfg["gates"]
    log("checking_isolation",case=case,peer_age_s=round(age,3))
    runner,expected,proof=handoff.trust(cfg,fam,r)
    need(all(expected[k]==v for k,v in info["records"][fam+str(r)].items()),"G2 reference changed")
    log("g2_pins_pass",case=case,elapsed=round(time.monotonic()-start,2))
    meta,frame,cpu,binding,xref,wire=runner.load_real_branch_via_cpu_worker(fam,r)
    proof["cpu"]=handoff.check_cpu(meta,cpu,expected,binding)
    need(digest(xref)==expected["input_sha256"] and len(xref)==2*3*r*r*4,"reference tensor")
    log("cpu_handoff_pass",case=case,tensors=meta["tensor_count"],elapsed=round(time.monotonic()-start,2))
    sys.path.extend(["/usr/lib/python3/dist-packages","/usr/local/lib/python3.12/dist-packages"])
    import numpy as np
    from PIL import Image
    need(np.__version__=="1.26.4" and Image.__version__=="12.2.0" and "torch" not in sys.modules,"host environment")
    rows=c.roster(info)
    picks=c.smoke_positions(rows,r)
    need(c.stream_hash(picks)==info["smoke_selection"][str(r)] and len(set(picks))==2,"sample selection")
    selected=picks if smoke else [i for i,row in enumerate(rows)if row[4]==r]
    count=len(selected)
    need(count==(2 if smoke else c.SIZE[r]),"branch count")
    log("source_bound",case=case,count=count)
    archive=c.ZIP.read_bytes()
    need(digest(archive)==info["images"]["zip_sha256"],"distribution digest")
    outputs=np.empty((count,512),dtype="<f4")
    state=dict(done=0,batches=0,decode_s=0.,reference=False)
    small={}
    hp=hashlib.sha256()
    synthetic=limits["cpu_gpu_rel_unit"]
    batch=2 if smoke else 200

    def feed():
        yield 2,xref
        need(state["reference"] and state["batches"]==1,"GPU reference required before releasing pixels")
        state["stream_start"]=time.monotonic()
        with zipfile.ZipFile(io.BytesIO(archive))as src:
            for pos in range(0,count,batch):
                ii=selected[pos:pos+batch]
                t=time.monotonic()
                buf=np.empty((len(ii),3,r,r),dtype="<f4")
                for j,i in enumerate(ii):
                    row=rows[i]
                    image=src.getinfo(row[0])
                    need(image.filename.startswith("tinyface/Testing_Set/"+c.roster_role(i)+"/")
                         and 0<image.file_size<=limits["max_member_bytes"],"member bounds")
                    buf[j]=pixels.preprocess(src.read(image),row,i,r,check=i in picks)
                    if i in picks:small[i]=digest(buf[j].tobytes())
                data=buf.tobytes()
                hp.update(data)
                state["decode_s"]+=time.monotonic()-t
                yield len(ii),data

    def harvest(n,data):
        need(len(data)==n*512*4,"output byte count")
        block=np.frombuffer(data,dtype="<f4").reshape(n,512)
        need(np.isfinite(block).all() and np.all(np.linalg.norm(block.astype(np.float64),axis=1)>1e-12),"finite nonzero vectors")
        if state["batches"]==0:
            need(n==2,"missing reference")
            ref=np.frombuffer(bytes.fromhex(meta["cpu_raw_hex"]),dtype="<f4").reshape(2,512)
            proof["synthetic"]=pixels.compare(ref,block,synthetic)
            state["reference"]=True
            log("reference_pass",case=case,**proof["synthetic"])
        else:
            offset=state["done"]
            need(state["reference"] and n==min(batch,count-offset),"batch alignment")
            outputs[offset:offset+n]=block
            state["done"]+=n
            if state["batches"]==1 or state["batches"]%50==0 or state["done"]==count:
                elapsed=max(.00001,time.monotonic()-state["stream_start"])
                rate=state["done"]/elapsed
                log("progress",case=case,n=state["done"],total=count,rate=round(rate,2),
                    eta_stream_s=round((count-state["done"])/rate,2),elapsed=round(time.monotonic()-start,2))
        state["batches"]+=1

    rec=runner.run_campaign_branch_stream(binding=binding,frame=frame,source=wire,
        expected_frame_sha256=expected["frame_sha256"],expected_per_key_root=expected["per_key_root"],
        batches_iter=feed(),on_batch_output=harvest,memory_fraction=limits["mem_fraction"],
        max_reserved_bytes=limits["gpu_reserved_max"],rlimit_cpu=limits["cpu_rlimit"],wall_s=limits["wall_gpu"],
        max_batch_size=200,repeat_check_first_batch=True)
    del frame,archive
    if rec["status"]!="PASS":
        c.put(c.REC/(case+".failed.json"),dict(stage=case,status="HOLD",time=c.now(),reason=rec.get("failure","")[:300],
            stderr=rec.get("stderr","")[-500:],completed=state["done"],reference=state["reference"]))
        raise RuntimeError("isolated stream")
    done=rec["done"]
    need(rec["metadata_guard_closed_before_seal"] and rec["cpuinfo_hidden_notice"] and rec["gpu_root_empty"]
         and not rec["watcher_alive"] and not rec["broker_alive"] and rec["returncode"]==0 and done["repeat_exact"]
         and done["verified_keys_pre"]==done["verified_keys_post"]==expected["tensor_count"]
         and done["peak_reserved"]<=limits["gpu_reserved_max"] and state["done"]==count
         and done["total_images"]==count+2 and state["batches"]==done["total_batches"]==1+(count+batch-1)//batch,
         "GPU stream postchecks")
    need("torch" not in sys.modules and not list(runner.G2_CPU_ROOT.iterdir()),"CPU isolation residue")
    need(len(small)==2 and all(i in small for i in picks),"pilot coverage")
    check_pixels=digest("".join(small[i]for i in picks).encode())
    need(np.isfinite(outputs).all() and not np.array_equal(outputs[0],outputs[1]) if smoke else np.isfinite(outputs).all(),"output check")
    if not smoke:
        pilot=c.cc(fam,r,True)
        sealed=get(pin(c.REC/"smoke.json",ticket["smoke_seal"]))
        first=get(pin(c.REC/(pilot+".gpu.json"),sealed["cases"][pilot]["receipt"]))
        need(first["pilot_pixels"]==check_pixels and first["status"]=="PASS","pilot preprocess drift")
        reference=np.load(pin(c.PRIVATE/(pilot+".npy"),first["sha256"]),allow_pickle=False)
        proof["pilot_agreement"]=pixels.compare(reference,outputs[[selected.index(i)for i in picks]],synthetic)
    for name,key in ticket["scripts"].items():pin(c.HERE/name,key)
    dest=c.PRIVATE/(case+".npy")
    with dest.open("xb")as f:
        np.save(f,outputs,allow_pickle=False)
    proof.update(status="PASS",id=c.ID,case=case,family=fam,r=r,smoke=smoke,ticket=sys.argv[2],images=count,batches=state["batches"]-1,
        order_hash=c.stream_hash(selected),pilot_pixels=check_pixels,pixels_sha256=hp.hexdigest(),row_hash=info["rows_hash"],
        sha256=c.sha(dest),shape=list(outputs.shape),dtype=str(outputs.dtype),elapsed=time.monotonic()-start,end=c.now(),
        device=limits["device"],compute=limits["compute"],cuda_available=True,torch=limits["torch_wsl"],cudnn=limits["cudnn"],
        pillow=Image.__version__,numpy=np.__version__,gpu_ms=done["synchronized_branch_ms"],stream_wall_s=rec["stream_wall_s"],
        gpu_seconds=rec["seconds"],decode_seconds=state["decode_s"],child_pid=rec["launch_pid"],
        peak_reserved=done["peak_reserved"],peak_allocated=done["peak_allocated"],peak_kib=done["peak_kib"],
        verified_pre_post=done["verified_keys_post"],repeat_bit_exact=done["repeat_exact"],limits=rec["limits"],
        driver_pins=True,metadata_denials=3,broker_closed=True,network_and_readonly_checked=True,no_supervisor_torch=True,
        cpu_and_gpu_roots_empty=True,temporary=True)
    h=c.put(c.REC/(case+".gpu.json"),proof)
    log("done",case=case,n=count,elapsed=round(proof["elapsed"],3),peak=done["peak_reserved"],sha=h)


if __name__=="__main__":
    main()
