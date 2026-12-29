"""One development crop becomes one tensor for a forced route. No resizing cascade."""
import hashlib
import io
import os
import stat

import numpy as np
from PIL import Image


def decode(raw, row, forced):
    if forced not in (14,28) or row["role"] not in ("Kd","fit"):
        raise ValueError("role/branch")
    if hashlib.sha256(raw).hexdigest()!=row["sha256"]:
        raise ValueError("training byte digest")
    wh=(int(row["width"]),int(row["height"]))
    if min(wh)<1 or max(wh) not in (14,15) or int(row["branch"])!={14:14,15:28}[max(wh)]:
        raise ValueError("non-boundary image")
    with Image.open(io.BytesIO(raw),formats=("JPEG","PNG")) as im:
        if im.format!=row["container"] or im.mode!="RGB" or im.size!=wh or getattr(im,"n_frames",1)!=1:
            raise ValueError("header vs sealed ledger")
        im.load()
        out=im.resize((forced,forced))
        arr=np.asarray(out,dtype=np.uint8).transpose(2,0,1).astype(np.float32)
    arr=(arr/np.float32(255)-np.float32(.5))/np.float32(.5)
    if arr.shape!=(3,forced,forced) or arr.dtype!=np.float32 or not np.isfinite(arr).all() or np.abs(arr).max()>1:
        raise ValueError("input contract")
    return arr


def restricted_file(root,parts,limit):
    """Linux only. Both directory components and the final training crop are opened without symlink traversal."""
    if (len(parts)!=3 or parts[0]!="training_set" or root.name!=parts[0] or
            any(p in ("",".","..") or any(c in p for c in ("/","\\","\0",":")) for p in parts)):
        raise ValueError("training file allowlist")
    flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC
    rootfd=os.open(root,flags|os.O_DIRECTORY)
    try:
        fd=os.open(parts[1],flags|os.O_DIRECTORY,dir_fd=rootfd)
        try:
            file=os.open(parts[2],flags|os.O_NONBLOCK,dir_fd=fd)
            with os.fdopen(file,"rb") as stream:
                st=os.fstat(file)
                if not stat.S_ISREG(st.st_mode) or not 0<st.st_size<=limit:
                    raise ValueError("file kind/size")
                data=stream.read(limit+1)
                if len(data)!=st.st_size:
                    raise ValueError("file changed")
                return data
        finally:
            os.close(fd)
    finally:
        os.close(rootfd)


def synthetic_agreement(cpu_hex,gpu_raw,limit):
    a=np.frombuffer(bytes.fromhex(cpu_hex),dtype="<f4").reshape(2,512).astype(np.float64)
    b=np.frombuffer(gpu_raw,dtype="<f4").reshape(2,512).astype(np.float64)
    n=np.linalg.norm(a,axis=1,keepdims=True)
    m=np.linalg.norm(b,axis=1,keepdims=True)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and min(n.min(),m.min())>0):
        raise ValueError("invalid synthetic reference")
    rel=float((np.linalg.norm(b-a,axis=1)/n.ravel()).max())
    unit=float(np.linalg.norm(a/n-b/m,axis=1).max())
    if max(rel,unit)>limit:
        raise ValueError("synthetic CPU/GPU mismatch")
    return dict(relative_l2=rel,unit_l2=unit)
