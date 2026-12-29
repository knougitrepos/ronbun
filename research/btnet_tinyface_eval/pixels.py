"""Data-only crop handling, no downloads or image writes."""
import io
import hashlib

def preprocess(raw,row,index,r,check=False):
    import numpy as np
    from PIL import Image
    if __package__:
        from . import contract as c
    else:
        import contract as c
    key,pin,w,h,branch,label=row
    prefix="tinyface/Testing_Set/"+c.roster_role(index)+"/"
    name=key[len(prefix):]
    c.need(key.startswith(prefix) and name.lower().endswith(".jpg")
           and all(t not in name for t in ("/","\\",":","..","\0")) and 0<len(raw)<=1048576
           and hashlib.sha256(raw).hexdigest()==pin,"unapproved image source")
    c.need(r==branch==c.route(w,h) and (label==-100)==(c.M<=index<c.G),"image route/role")
    with Image.open(io.BytesIO(raw),formats=("JPEG",)) as im:
        c.need(im.size==(w,h) and im.mode=="RGB" and im.format=="JPEG" and getattr(im,"n_frames",1)==1,"image header")
        im.load()
        out=im.resize((r,r))
        arr=np.asarray(out,dtype=np.uint8).transpose(2,0,1).astype(np.float32)
        arr=(arr/np.float32(255)-np.float32(.5))/np.float32(.5)
        if check:
            lock=im.resize((r,r),resample=Image.Resampling.BICUBIC)
            ref=np.frombuffer(lock.tobytes(),dtype=np.uint8).reshape(r,r,3).transpose(2,0,1).astype(np.float32)
            ref/=np.float32(255)
            ref-=np.float32(.5)
            ref/=np.float32(.5)
            c.need(np.array_equal(ref,arr),"resize or value transform")
    c.need(arr.shape==(3,r,r) and arr.dtype==np.float32 and np.isfinite(arr).all() and np.abs(arr).max()<=1,
           "tensor contract")
    return arr

def compare(x,y,bound):
    import numpy as np
    a=np.asarray(x,dtype=np.float64)
    b=np.asarray(y,dtype=np.float64)
    n=np.linalg.norm(a,axis=1,keepdims=True)
    m=np.linalg.norm(b,axis=1,keepdims=True)
    if not (a.shape==b.shape==(2,512) and np.isfinite(a).all() and np.isfinite(b).all() and min(n.min(),m.min())>1.e-12):
        raise ValueError("finite reference shape")
    rel=float((np.linalg.norm(b-a,axis=1)/n.ravel()).max())
    unit=float(np.linalg.norm(a/n-b/m,axis=1).max())
    if max(rel,unit)>bound:
        raise ValueError("unit or relative mismatch")
    return dict(relative_l2=rel,unit_l2=unit)
