"""Windows provenance check. Opens only the two hash-pinned label MAT streams and test JPEG members."""
import csv
import io
import os
import re
import struct
import sys
import time
import warnings
import zipfile
import hashlib
from collections import Counter
from pathlib import PurePosixPath
from importlib.metadata import version
from shutil import disk_usage
from . import contract as c
from .contract import need, pin, get, sha, log, digest


def pinned_prior():
    z=get(c.META/"07_final.json")
    d=get(c.PRE/"07_final.json")
    h=get(c.SYN/"12_final.json")
    need(h["verdict"]=="PASS_PYTHON_SYNTHETIC_ONLY" and h["member_count"]==212
         and h["reused_results"]["tests_passed"]==77 and h["reused_results"]["case_totals"]["conditions"]==80
         and h["methods"]["matlab_numeric_equivalence"]=="UNVERIFIED","prior scope")
    out={}
    for listing, items in (
        (z["files_relative_to_ronbun_without_self"],[c.META/"01_metadata.json",c.META/"02_lineage.json"]),
        (d["files_relative_to_ronbun_without_self"],[c.PRE/"02_evaluator_contract.json",c.PRE/"05_plan_and_budget.json"]),
        (h["files_without_self"],[c.SYN/"validation_01/final.json",c.SYN/"08_audit.json",c.SYN/"11_audit.json",
                                   c.SCRIPTS/"__init__.py",c.SCRIPTS/"mat_io.py",c.SCRIPTS/"evaluator.py"])):
        for p in items:
            key=p.relative_to(c.BASE).as_posix()
            v=listing[key]
            pin(p,v["sha256"])
            need(p.stat().st_size==v["bytes"],"metadata length")
            out[key]=v["sha256"]
    return out


def dual_pairs(stored, restored, role, n, expected_order):
    """Reject lossy, complex, or unregistered label representations before conversion."""
    import numpy as np
    from research.btnet_tinyface.mat_io import _names
    key=role+"_ids"
    cell=role+"_set"
    for values,dtype in ((stored,np.uint16),(restored,np.float64)):
        labels=values[key]
        names=values[cell]
        need(labels.shape==names.shape==(n,1),"role shape")
        need(labels.dtype==np.dtype(dtype) and names.dtype.kind=="O","role storage or restoration type")
        need(np.isfinite(labels).all() and np.all(np.abs(labels)<2**53),"role range")
        need(np.array_equal(np.floor(labels),labels) and not np.any(labels.astype(np.float64)==-100),"invalid label")
    need(np.array_equal(stored[key],restored[key]),"numeric change on restore")
    names=_names(stored[cell])
    need(names==_names(restored[cell]) and all(valid_name(s)for s in names),"cell order or name")
    pairs=list(zip(names,restored[key][:,0].astype("int64").tolist(),strict=True))
    need(c.stream_hash(pairs)==expected_order,"reference order digest")
    return pairs


def roles_from_mat(role,raw,record):
    from scipy.io import loadmat,whosmat
    n=c.M if role=="gallery" else c.Q
    need(role in ("probe","gallery") and raw.startswith(b"MATLAB 5.0 MAT-file")
         and len(raw)<30000 and raw[124:128].hex()=="0001494d","MAT form")
    evidence=get(c.DOC/"01_diagnostic.json")["rows"][role]
    need(digest(raw)==evidence["source"]["sha256"],"diagnostic reference")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        desc=whosmat(io.BytesIO(raw))
        need(sorted(desc)==sorted((k,tuple(d),t)for k,d,t in record["whosmat"]),"MAT header")
        results=[]
        for mode in (False,True):
            obj=loadmat(io.BytesIO(raw),squeeze_me=False,chars_as_strings=True,mat_dtype=mode,
                        verify_compressed_data_integrity=True)
            need(not obj.get("__globals__") and {k for k in obj if not k.startswith("__")}=={role+"_ids",role+"_set"},"MAT slots")
            results.append(obj)
    return dual_pairs(*results,role,n,evidence["stored"]["order_sha256"])


def valid_name(s):
    return (type(s) is str and 0<len(s)<256 and s.lower().endswith(".jpg")
            and not any(v in s for v in ("/","\\","\x00",":","..","\r","\n")))


def docs_and_names(e):
    h=get(c.SYN/"12_final.json")
    live={}
    for key,obj in e["author_docs"].items():
        f=pin(c.TF.parent/key,obj["sha256"])
        need(f.stat().st_size==obj["bytes"] and f.resolve().is_relative_to(c.TF),"source size/path")
        if key.endswith(".m"):
            need(h["original_author_scripts"][f.name]==obj,"original evaluator mismatch")
        live[key]=obj
    need(len(live)==7,"source set")
    tests=c.TF/"Testing_Set"
    groups=[]
    roles=e["roles_from_stage3"]
    for role,folder,stem in [("gallery",c.ROLES[0],"gallery_match"),("distractor",c.ROLES[1],None),("probe",c.ROLES[2],"probe")]:
        p=tests/folder
        need(p.resolve()==p and p.is_dir(),"test directory")
        with os.scandir(p)as items:
            names=sorted(item.name for item in items if item.name.lower().endswith(".jpg") and item.is_file(follow_symlinks=False))
        need(len(names)==roles[role]["images"]==len(set(n.casefold() for n in names))
             and all(valid_name(s) for s in names),"directory membership")
        if stem:
            fn=stem+"_img_ID_pairs.mat"
            raw=(tests/fn).read_bytes()
            need(digest(raw)==live["tinyface/Testing_Set/"+fn]["sha256"]==live["tinyface/Face_Identification_Evaluation/"+fn]["sha256"],"paired MAT")
            pairs=roles_from_mat(role,raw,e["label_mat"][fn])
            need(sorted(s for s,i in pairs)==names and c.stream_hash(pairs)==roles[role]["order_sha256_from_stage3"],"author row order")
        else:
            need(c.stream_hash(names)==roles[role]["name_set_sha256_from_stage3"],"ordered distractor names")
            pairs=[(s,-100)for s in names]
        groups.append(pairs)
    enroll=set(q for _,q in groups[0]); queries=set(q for _,q in groups[-1])
    need(queries<=enroll and len(enroll)==2569 and len(queries)==2563 and len(enroll-queries)==6,"enrollment")
    return groups,live


def ledger(lineage):
    ledger_file=c.F/"FaceX-Zoo/fine-tune/data/protocols/local_qmul_v1/tinyface/image_hashes.csv"
    h=lineage["source_hashes"][ledger_file.as_posix()]
    pin(ledger_file,h)
    records={}
    with ledger_file.open(encoding="utf-8-sig",newline="")as f:
        for r in csv.DictReader(f):
            key=r["image_path"].replace("\\","/")
            if not key.startswith("Testing_Set/"):
                continue
            need(key not in records and re.fullmatch("[a-f0-9]{64}",r["sha256"]),"source ledger")
            records[key]=[int(r["bytes"]),int(r["width"]),int(r["height"]),r["sha256"]]
    need(len(records)==c.N,"ledger count")
    return records,h


def jpg_header(raw):
    need(raw[:2]==b"\xff\xd8","SOI")
    at=2
    for _ in range(256):
        need(raw[at]==255,"marker")
        while raw[at]==255:
            at+=1
        code=raw[at]
        need(192<=code<=254 and not 208<=code<=218,"JPEG marker")
        at+=1
        k=int.from_bytes(raw[at:at+2],"big")
        need(2<=k<=65535 and at+k<=len(raw),"JPEG segment")
        if code in (192,193,194,195,197,198,199,201,202,203,205,206,207):
            bits,height,width,n=struct.unpack(">BHHB",raw[at+2:at+8])
            need(k==8+3*n and bits==8 and n in (1,3),"JPEG precision/components")
            return width,height,n
        at+=k
    raise ValueError("SOF missing")


def image_evidence(lineage,groups,live,e):
    hist=lineage["archives"]["tiny"]
    records,ledger_digest=ledger(lineage)
    need(c.ZIP.resolve()==c.ZIP and c.ZIP.stat().st_size==hist["zip_bytes"],"archive size or path")
    zraw=c.ZIP.read_bytes()
    zh=digest(zraw)
    rows=[]; modes=Counter(); by_role={}
    with zipfile.ZipFile(io.BytesIO(zraw))as z:
        h=hashlib.sha256()
        seen=set()
        for f in z.infolist():
            if f.is_dir():
                continue
            rel=PurePosixPath(f.filename).relative_to("tinyface")
            need(".." not in rel.parts and not rel.is_absolute() and f.filename not in seen and not f.flag_bits&1,"ZIP directory")
            seen.add(f.filename)
            h.update(f"{rel.as_posix()}\t{f.file_size}\t{f.CRC}\n".encode())
        need(h.hexdigest()==hist["selected_directory_sha256"],"archive metadata")
        for key,expected in live.items():
            need(z.getinfo(key).file_size==expected["bytes"] and digest(z.read(key))==expected["sha256"],"distribution docs")
        log("zip_directory_ok",test=c.N)
        tm=time.monotonic()
        for role,folder,pairs in zip(("gallery","distractor","probe"),c.ROLES,groups,strict=True):
            cnt=Counter()
            for name,uid in pairs:
                path="Testing_Set/"+folder+"/"+name
                length,w,ht,d=records.pop(path)
                key="tinyface/"+path
                need(0<length==z.getinfo(key).file_size<=1048576,"byte size")
                raw=z.read(key)
                need(digest(raw)==d,"test image identity")
                x,y,n=jpg_header(raw)
                need((x,y)==(w,ht),"frame size mismatch")
                b=c.route(w,ht)
                cnt[str(b)]+=1
                modes[str(n)]+=1
                rows.append([key,d,w,ht,b,uid])
                if len(rows)%40000==0:
                    log("verified_sha",done=len(rows),total=c.N,seconds=round(time.monotonic()-tm,2))
            need(dict(cnt)==e["roles_from_stage3"][role]["branches"],"pre-existing routes")
            by_role[role]=dict(cnt)
    need(not records and len(rows)==c.N and Counter(x[4]for x in rows)==c.SIZE,"route totals")
    positive=set((x[1],x[5])for x in rows[:c.M])
    identical=sum((x[1],x[5]) in positive for x in rows[c.G:])
    need(identical==149,"retained image repetitions")
    return rows,dict(zip_sha256=zh,ledger_sha256=ledger_digest,dir_sha256=hist["selected_directory_sha256"],
                     test_hashes_verified=c.N,training_members_opened=0,component_counts=dict(modes),
                     roles=by_role,positive_digest_matches=identical)


def codebooks(cfg,lineage):
    import numpy as np
    archive=c.F/"ronbun_archive"/cfg["ground"]["archive"]/"COPY_MANIFEST.json"
    index=get(pin(archive,cfg["pins"]["archive_manifest"]))
    need(index["status"]=="PASS_ALL_SHA256_VERIFIED","G5 archive incomplete")
    archived={r["source"]:r["sha256"] for r in index["files"]}
    rec=c.SUP/"survface_btnet_campaign_20261225_v1/05_g5_g7_receipt.json"
    summary=get(pin(rec,"fe2225ca708f122dfe48285f3b3bf37556682a2eb8b348c37b225ce7ec0a45f2"))
    need(summary["status"]=="PASS" and str(c.CODEC)==summary["out_dir"] and lineage["prior"]["g2_counts"]["P"]==[1251,51620],"P lineage")
    src=get(pin(c.CODEC/"summary/summary.json",summary["summary_sha256"]))
    out={}
    for fam in c.FAMS:
        p=c.book(fam)
        prev=lineage["prior"]["family"][fam]["codec_receipts"]["PQ64"]
        need(archived[str(p)]==prev["archive_sha256"]==c.BOOK[fam] and p.stat().st_size==prev["filesystem_size"]==524416,
             "G5 codebook origin")
        key=src[fam+"_meta"]["codec_stats"]["PQ64"]
        need(all(key[k]==prev[k]==v for k,v in dict(p_train_count=51620,seed=8972,m=64,nbits=8,subspace_dim=8,niter=25,nredo=1).items()),"PQ64 contract")
        a=np.load(pin(p,c.BOOK[fam]),allow_pickle=False)
        need(a.shape==(64,256,8) and a.dtype==np.float32 and a.nbytes==524288 and np.isfinite(a).all(),"centroids")
        out[fam]=dict(prev,path=str(p),loaded_numeric=True)
    need(out["FT"]["archive_sha256"]!=out["Parent"]["archive_sha256"],"model-specific books")
    return out


def references(cfg):
    pins=cfg["pins"]
    final=get(pin(c.TR/"07_stage2_final.json",pins["transfer"]))
    summary=get(pin(c.TR/"06_stage2_summary_02.json",pins["summary"]))
    need(final["g2_gpu_transfer_technical_ready"] and final["cases_verified"]==8 and final["classifier_members_opened"]==0
         and final["summary_sha256"]==pins["summary"],"G2 GPU path")
    pin(c.BASE/"research/btnet_campaign/wsl_gpu_runner.py",pins["wsl_runner"])
    pin(c.TR/"transfer_policy.py",pins["transfer_policy"])
    for file,h in summary["own_scripts"].items():
        pin(c.TR/file,h)
    proof={}
    for fn,h in summary["case_receipts"].items():
        ref=get(pin(c.TR/fn,h))
        fam,r=ref["case"]
        need(fam in c.FAMS and r in c.BRANCHES and ref["tensor_count"]==(475 if r==112 else 469)
             and ref["gpu_repeat_bit_exact"] and ref["classifier_members_opened"]==0,"transfer case")
        proof[fam+str(r)]={k:ref[k]for k in ("member_sha256","frame_sha256","tensor_count","input_sha256")}
    need(len(proof)==8,"reference count")
    return proof


def main():
    t=time.monotonic()
    need(c.WIN and sys.version_info[:2]==(3,11)and sys.flags.dont_write_bytecode and sys.argv[1:]==["--local-input-only"],"launch")
    cfg=c.auth()
    need(not any(c.OUT.iterdir()) and not any(c.ARCH.iterdir()) and disk_usage(c.OUT).free>8*1024**3,"new local store")
    pre=pinned_prior()
    e=get(c.PRE/"02_evaluator_contract.json")
    lineage=get(c.META/"02_lineage.json")
    prior=references(cfg)
    codecs=codebooks(cfg,lineage)
    log("prior_verified",books=2,g2=len(prior))
    groups,live=docs_and_names(e)
    log("mat_pass",gallery=c.G,probes=c.Q,protocol="image")
    rows,image=image_evidence(lineage,groups,live,e)
    sample={str(r):c.stream_hash(c.smoke_positions(rows,r))for r in c.BRANCHES}
    need("torch" not in sys.modules,"unexpected import")
    c.PRIVATE.mkdir()
    c.REC.mkdir()
    digest_rows=c.put(c.PRIVATE/"rows.json",rows)
    result=dict(id=c.ID,created=c.now(),status="PASS",input_only=True,authority=c.RECORDS[c.DOC/"00_authority.json"],
                prior=pre,author=live,records=prior,books=codecs,images=image,smoke_selection=sample,
                rows_hash=digest_rows,inputs=[c.M,c.D,c.Q],new_fit=False,unmatched_queries=0,
                ordered_source= "MAT match / ascending distractor file name / MAT probe",
                protocol=e["protocol"],versions={k:version(k)for k in ("numpy","scipy","faiss-cpu","Pillow")},
                python=sys.version.split()[0],matlab_runtime="UNVERIFIED",KEEP_RAW_RESULTS=c.KEEP_RAW_RESULTS,
                code=c.scripts(),seconds=time.monotonic()-t)
    checksum=c.put(c.REC/"inputs.json",result)
    log("input_pass",sha256=checksum,components=image["component_counts"],seconds=round(result["seconds"],3))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        p=c.OUT/"HOLD.json"
        if not p.exists() and not (c.OUT/"COMPLETED").exists() and sys.argv[1:]==["--local-input-only"]:
            c.put(p,dict(kst=c.now(),stage="inputs",error=type(exc).__name__,status="HOLD"))
        raise
