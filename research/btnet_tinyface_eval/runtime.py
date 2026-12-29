"""Read-only dry check of G2 runtime and binding pins in the offline guest; no torch, samples or model loading."""
from pathlib import Path
import sys
import os
import time

if __name__=="__main__":
    if not (sys.platform=="linux" and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode):
        raise SystemExit("isolated WSL only")
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import contract as c

INPUT_HASH="6d6c9b2ad7cf402f84b0fc571bc984e04d61c4c0a136f2d13bf4bb4cd827fa81"


def main():
    import handoff
    t=time.monotonic()
    need=c.need
    need(sys.argv[1:]==["--precheck-no-forward"] and os.getuid()==os.getgid()==1000 and not (c.REC/"dry.json").exists(),"privilege or argv")
    cfg=c.auth()
    info=c.get(c.pin(c.REC/"inputs.json",INPUT_HASH))
    for name,key in info["code"].items():
        c.pin(c.HERE/name,key)
    need(info["id"]==c.ID and info["status"]=="PASS" and info["images"]["component_counts"]=={"3":c.N},"source")
    evidence={}
    for fam in c.FAMS:
        c.log("trust_start",family=fam)
        runner,reference,proof=handoff.trust(cfg,fam,112)
        import transfer_policy as tp
        summary=c.get(c.TR/"06_stage2_summary_02.json")
        for r in c.BRANCHES:
            name,=[k for k in summary["case_receipts"] if k.endswith(f"_{fam}_{r}.json")]
            rec=c.get(c.pin(c.TR/name,summary["case_receipts"][name]))
            need(list(tp.load_trusted_binding((fam,r)))==rec["binding"] and rec["case"]==[fam,r]
                 and rec["tensor_count"]==(475 if r==112 else 469),"transfer contract")
        evidence[fam]=proof
        c.log("trust_pass",family=fam,bindings=4,seconds=round(time.monotonic()-t,2))
    need("torch" not in sys.modules,"host torch")
    sys.path.extend(["/usr/lib/python3/dist-packages","/usr/local/lib/python3.12/dist-packages"])
    import numpy as np
    from PIL import Image
    need(np.__version__=="1.26.4" and Image.__version__=="12.2.0","guest preprocessing")
    out=dict(kst=c.now(),status="PASS",id=c.ID,uid=os.getuid(),inputs=INPUT_HASH,evidence=evidence,
             torch_imported=False,forwards=0,weight_deserialization=False,real_images=0,
             scripts=c.scripts(),numpy=np.__version__,pillow=Image.__version__,elapsed=time.monotonic()-t)
    h=c.put(c.REC/"dry.json",out)
    c.log("dry_pass",sha256=h,elapsed=round(out["elapsed"],2))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        if not (c.OUT/"HOLD.json").exists() and not (c.OUT/"COMPLETED").exists():
            c.put(c.OUT/"HOLD.json",dict(stage="WSL_precheck",state="HOLD",error=type(exc).__name__,at=c.now()))
        raise
