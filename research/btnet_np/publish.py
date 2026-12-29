"""Seal an audited run. Never modify an earlier published run."""
from . import contract as c
from pathlib import Path
import zipfile
from .run import verify_previous,snapshot,sources


def finish(run,cfg):
    c.require(not (run/"COMPLETED").exists() and not (run/"run_manifest.json").exists(),"immutable")
    check=run/"checks"
    manifest=c.read(check/"audit.json")
    c.require(manifest["previous"]==verify_previous(run,"audit") and manifest["status"]=="PASS","audit chain")
    for k,h in manifest["artifacts"].items():c.check_file(run/k,h)
    for k,h in manifest["code"].items():c.check_file(c.PKG/k,h)
    s=run/"summary"
    core=[]
    for mode in ("B","A"):
        for r in c.csvrows(s/f"{mode}_conditions.csv"):
            if r["target"]=="1" and r["profile"]=="PQ64":
                core.append({k:r[k] for k in ("family","profile","target","method","guard","tp","n_k","tpir_pct",
                             "fp","n_u","fpir_pct","target_met","rank_fail","threshold_fail")})
    c.require(len(core)==112,"primary table")
    c.table(s/"pq64_1pct.csv",core)
    c.write(s/"overview.json",dict(run=run.name,config=c.CONFIG_PIN,protocol=c.PROTOCOL_PIN,
            checks=manifest["result"],audit=c.sha(check/"audit.json"),keep_raw_results=cfg["keep_raw_results"],
            formal_fpir_guarantee=False,official_used=False,real_face_authority_confirmed=False))
    doc=c.PKG/"HOW_TO_READ.md"
    guide=s/"HOW_TO_READ.md"
    with guide.open("xb") as f:f.write(doc.read_bytes())
    lite=["HOW_TO_READ.md","overview.json","pq64_1pct.csv","partition.csv","A_redraw.csv"]
    def archive(files,target):
        with zipfile.ZipFile(target,"x",compression=zipfile.ZIP_DEFLATED) as z:
            for name in files:z.write(s/name,name)
        with zipfile.ZipFile(target) as z:
            c.require(z.testzip() is None and all(c.hash_bytes(z.read(n))==c.sha(s/n) for n in files),"bundle")
        return dict(count=len(files),archive_bytes=target.stat().st_size,
                    estimated_tokens=sum((s/n).stat().st_size for n in files)//3,sha256=c.sha(target))
    bundles={"primary":archive(lite,run/"primary.zip"),
             "tables":archive(sorted(p.name for p in s.iterdir()),run/"summary_bundle.zip")}
    index={n:dict(bytes=p.stat().st_size,sha256=c.sha(p)) for n,p in snapshot(run).items()}
    if not cfg["keep_raw_results"]:
        # Exact files of this fresh, fully audited run only. No recursive cleanup.
        for k in list(index):
            if not k.startswith("private/"):continue
            p=run/k
            c.require(p.parent.resolve()==(run/"private").resolve() and not p.is_symlink()
                      and p.suffix==".npz" and c.sha(p)==index[k]["sha256"],"private file")
            p.unlink()
            del index[k]
    meta=dict(schema="btnet.np.development.v1",run_id=run.name,status="completed",
              began_kst=c.read(check/"preflight.begin.json")["began"],end_kst=c.now(),
              keep_raw_results=cfg["keep_raw_results"],source=c.sha(check/"source_hashes.json"),
              repo=c.git_state(),checks=manifest["result"],code=sources(),guide_sha=c.sha(doc),bundles=bundles,
              official_test=False,formal_fpir_guarantee=False,external_release=False,files=index)
    pin=c.write(run/"run_manifest.json",meta)
    with (run/"COMPLETED").open("x",encoding="ascii") as f:f.write(pin+"\n")
    print("COMPLETED",pin,len(index),sum(item["bytes"] for item in index.values()),flush=True)
