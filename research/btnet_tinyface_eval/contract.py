"""Run-local contract shared by Windows and isolated Linux orchestration. No model code."""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
WIN = sys.platform == "win32"
F = Path("F:/" if WIN else "/mnt/f")
ID = "btnet_tinyface_official_20261227_v2"
SUP = BASE / "publish/support"
DOC = SUP / ID
STORE = F / "ronbun_results"
OUT = STORE / ID
PRIVATE = OUT / "private"
REC = OUT / "checks"
ARCH = F / "ronbun_archive" / ID
TF = F / "face_datasets/tinyface"
ZIP = TF.with_suffix(".zip")
META = SUP / "btnet_official_protocol_stage3_20261226_v1"
PRE = SUP / "btnet_tinyface_preflight_20261226_v1"
SYN = SUP / "btnet_tinyface_python_synthetic_20261226_v1"
HOLD = SUP / "btnet_tinyface_official_gate_20261227_v1"
BOUND = SUP / "btnet_boundary_dev_20261226_v1"
BPKG = BASE / "research/btnet_boundary"
CONFIG = BASE / "configs/experiments/btnet_boundary_dev_v1.json"
TR = SUP / "survface_btnet_g2_transfer_20261225_v1"
SCRIPTS = BASE / "research/btnet_tinyface"
CODEC = STORE / "btnet_pq_fbcc_v1/btnet_g5_g7_pq_fbcc_20261225_v1"
BOOK = {"Parent":"94b64a8be8260e2a2abd5612eb15779500b950c916a39c4cf0a13c54395459e2",
        "FT":"323622bc5f198669984ea002cef2b68af4c4ce049267961324bbd0a1895511b5"}
FAMS = ("Parent","FT")
BRANCHES = (112,28,14,7)
SIZE = {112:35618,28:65565,14:53521,7:6895}
ROLES = ("Gallery_Match","Gallery_Distractor","Probe")
M, D, Q = 4443, 153428, 3728
G = M + D
N = G + Q
RECORDS = {META/"07_final.json":"e3d2422384d9b1b330a84b05df0eb544dc5d0ac0f625851509daba90f5fc4114",
           PRE/"07_final.json":"07eb138774ee3af3bb18c37196a1f6de7cfefe66b058b57393678da8169252f6",
           SYN/"12_final.json":"5c3a533c41a16db3c2c7cf6bd90ff1e3095b518344cbe7bb3589ae43ff3925eb",
           HOLD/"06_hold.json":"8af8d1b508bfbba5d75d9286614aaff2110843821e258d0f212cc75e3f663ec8",
           BOUND/"07_final.json":"9a6c814075c02f08e3fccd74ab8e979dddf366080846e28920a296194618a3a9",
           DOC/"00_authority.json":"d39bfb22ec28daef4bc38dffbebae0d4dc969c5e28ef445692a70126905b8de2",
           DOC/"01_diagnostic.json":"ec47774f9584b70cbd78ba93aa7f443a285c29c74162f0c251896592b218c678",
           DOC/"00_scope.json":"632479d222f108090419b766bfaa1a634cb514c5c4ff64c3c60c01d43c08371d",
           SUP/"btnet_tinyface_official_20261227_v1/05_final.json":"7d362453d604a8b76a28ca52895f659daf5c4f3522a5cb3e329cba070dc45f6d"}
KEEP_RAW_RESULTS = False  # The authorization for this run does not cover indefinite per-row retention.
SEED = 8972

def need(value, label):
    if not value:
        raise ValueError(label)

def now():
    return datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="milliseconds")

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def digest(data):
    return hashlib.sha256(data).hexdigest()

def pin(p, h):
    p=Path(p)
    need(p.is_file() and not p.is_symlink() and sha(p)==h, "fingerprint: "+p.name)
    return p

def get(p):
    return json.loads(p.read_bytes())

def put(p, data):
    with p.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    return sha(p)

def log(stage, **extra):
    print(json.dumps(dict(kst=now(),stage=stage,**extra),separators=(",",":"),allow_nan=False),flush=True)

def stream_hash(iterable):
    h=hashlib.sha256()
    for row in iterable:
        h.update((json.dumps(row,separators=(",",":"),ensure_ascii=False)+"\n").encode())
    return h.hexdigest()

def route(w,h):
    need(0 < min(w,h) <= max(w,h) <= 145, "image dimension range")
    n=max(w,h)
    return 7 if n<=7 else 14 if n<=14 else 28 if n<=28 else 112

def roster_role(i):
    need(0<=i<N,"roster index")
    return ROLES[0] if i<M else ROLES[1] if i<G else ROLES[2]

def book(family):
    need(family in FAMS,"model")
    return CODEC/"raw"/family/"PQ64_centroids.npy"

def auth():
    need(not sys.flags.optimize and not KEEP_RAW_RESULTS and not (OUT/"COMPLETED").exists()
         and not (OUT/"HOLD.json").exists(),"closed or invalid run")
    for path, key in RECORDS.items():
        pin(path,key)
    record=get(DOC/"00_authority.json")
    need(record["id"]==ID and record["stage"]=="NEW_SCOPE_RESEARCHER_DIRECTED_EXPLORATORY_ONLY"
         and record["institutional_determination"]==record["retention_entitlement"]=="UNVERIFIED"
         and not any(record[k] for k in ("KEEP_RAW_RESULTS","network_transfer","fit","institutional_approval"))
         and not record["previous_hold"]["findings"]["operative_denial_found"]
         and get(HOLD/"06_hold.json")["gate"]=="HOLD","scope")
    diag=get(DOC/"01_diagnostic.json")
    need(diag["status"]=="PASS_DTYPE_ONLY" and diag["all_probes_mated"] and diag["only_previous_dtype_condition"]
         and all(all(g["checks"].values()) for g in diag["rows"].values()),"diagnostic scope")
    files=get(BOUND/"07_final.json")["local_project_files"]
    for p in (CONFIG,*(BPKG/k for k in ("__init__.py","isolate.py","pixels.py","contract.py","source.py"))):
        pin(p,files[p.relative_to(BASE).as_posix()]["sha256"])
    return get(CONFIG)

def cc(fam,r,smoke):
    need(fam in FAMS and r in BRANCHES and type(smoke)==bool,"case")
    return ("smoke_" if smoke else "full_")+fam+"_"+str(r)

def scripts():
    return {p.name:sha(p) for p in sorted(HERE.glob("*.py"))}

def roster(ready):
    src=pin(PRIVATE/"rows.json",ready["rows_hash"])
    rows=get(src)
    need(len(rows)==N and all(len(row)==6 for row in rows),"source rows")
    return rows

def smoke_positions(rows,r):
    # Prefer two different roles on each populated route. The 7 px branch contains only distractors.
    roles={112:(0,2),28:(0,2),14:(2,1),7:(1,1)}[r]
    chosen=[]
    for role in roles:
        idx=min((i for i,x in enumerate(rows) if x[4]==r and roster_role(i)==ROLES[role] and i not in chosen),
                key=lambda j:digest(f"{SEED}/{r}/{j}".encode()))
        chosen.append(idx)
    return chosen
