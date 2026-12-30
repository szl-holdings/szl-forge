"""Original CPU-only, exact rational synthetic trainer; no torch, no real corpus."""
from fractions import Fraction as Q
import argparse, hashlib, json, os, pathlib, sys

ACC = 3
N = 18
SEED = 177013
MOD = 2**32
SCHEMA = "szl.synthetic-resumable-checkpoint/v1"
CONFIG = {"accumulation": ACC, "rows": N, "seed": SEED, "algorithm": "exact-linear-momentum-decay-v1", "data_parallel_degree": 1}
ROWS = [{"id": f"synthetic-{i:02d}", "x":[1, (i%7)-3], "y":(i*7%13)-6} for i in range(N)]
# Data source order is fixed, permuted without an external runtime dependency.
ORDER = [(5*i+7)%N for i in range(N)]
SOURCE = pathlib.Path(__file__).read_bytes()

def require(test, why):
    if not test:
        raise ValueError(why)

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()

def sha(data):
    return hashlib.sha256(data).hexdigest()

def strict_float_free(text):
    def pairs(seq):
        out={}
        for k,v in seq:
            require(k not in out,"duplicate JSON field")
            out[k]=v
        return out
    def reject(x): raise ValueError("floating or nonfinite input forbidden")
    return json.loads(text,object_pairs_hook=pairs,parse_float=reject,parse_constant=reject)

def frac(v):
    require(type(v) is list and len(v)==2 and all(type(x) is int and abs(x).bit_length()<=4096 for x in v),"invalid rational")
    require(v[1]>0,"nonpositive denominator")
    val=Q(*v)
    require([val.numerator,val.denominator]==v,"noncanonical rational")
    return val

def enc(v): return [v.numerator,v.denominator]
def vector(v):
    require(type(v) is list and len(v)==2,"vector shape")
    return [frac(x) for x in v]
def qs(v): return [enc(x) for x in v]

def identities():
    return {"source_sha256":sha(SOURCE),"config_sha256":sha(canonical(CONFIG)),"dataset_sha256":sha(canonical(ROWS)),"order_sha256":sha(canonical(ORDER))}

def new():
    return {"cursor":0,"slot":0,"optimizer_step":0,"scheduler_step":0,"rng":SEED,"w":[[0,1],[0,1]],"velocity":[[0,1],[0,1]],"pending":[[0,1],[0,1]]}

def validate(state):
    require(type(state) is dict and set(state)==set(new()),"state fields incomplete or extra")
    for k in ("cursor","slot","optimizer_step","scheduler_step","rng"):
        require(type(state[k]) is int,"integer state required")
    require(0<=state["cursor"]<=N,"cursor bounds")
    require(state["slot"]==state["cursor"]%ACC,"accumulation slot mismatch")
    require(state["optimizer_step"]==state["scheduler_step"]==state["cursor"]//ACC,"optimizer/scheduler cursor mismatch")
    require(0<=state["rng"]<MOD,"rng bounds")
    for k in ("w","velocity","pending"): vector(state[k])
    if state["slot"]==0: require(vector(state["pending"])==[0,0],"pending gradient without allocation")
    return state

def tick(state):
    validate(state)
    i=state["cursor"]
    require(i<N,"dataset exhausted")
    row=ROWS[ORDER[i]]
    rng=(1664525*state["rng"]+1013904223)%MOD
    # Original stochastic target perturbation from explicit portable RNG.
    noise=Q((rng>>24)%7-3,16)
    w=vector(state["w"])
    v=vector(state["velocity"])
    g=vector(state["pending"])
    err=sum((a*b for a,b in zip(w,row["x"])),Q(0))-row["y"]+noise
    pending=[a+err*x for a,x in zip(g,row["x"])]
    slot=state["slot"]+1
    step=state["optimizer_step"]
    update=None
    if slot==ACC:
        lr=Q(1,32+step*8)
        v=[Q(3,4)*a+b/ACC for a,b in zip(v,pending)]
        changes=[-lr*a for a in v]
        w=[a+b for a,b in zip(w,changes)]
        step+=1
        update={"step":step,"lr":enc(lr),"delta":qs(changes),"w":qs(w),"velocity":qs(v)}
        pending=[Q(0),Q(0)];slot=0
    state={"cursor":i+1,"slot":slot,"optimizer_step":step,"scheduler_step":step,"rng":rng,"w":qs(w),"velocity":qs(v),"pending":qs(pending)}
    return validate(state),{"cursor":i,"batch_id":row["id"],"rng":rng,"gradient":qs([err*x for x in row["x"]]),"update":update}

def envelope(state):
    return {"schema":SCHEMA,"identity":identities(),"state":validate(state)}

def load(path, expected_sha):
    p=pathlib.Path(path)
    require(p.stat().st_size<=65536,"checkpoint too large")
    raw=p.read_bytes()
    require(sha(raw)==expected_sha,"checkpoint digest mismatch")
    doc=strict_float_free(raw)
    require(type(doc) is dict and set(doc)=={"schema","identity","state"},"checkpoint envelope incomplete")
    require(doc["schema"]==SCHEMA,"model-only or unsupported checkpoint")
    require(doc["identity"]==identities(),"source, configuration, dataset or effective degree identity mismatch")
    return validate(doc["state"])

def write(path, doc):
    p=pathlib.Path(path)
    data=canonical(doc)
    # New scratch outputs only; never overwrite.
    with p.open("xb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    return sha(data)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stop",type=int,required=True)
    p.add_argument("--checkpoint-in")
    p.add_argument("--expected-sha")
    p.add_argument("--checkpoint-out",required=True)
    p.add_argument("--trace-out",required=True)
    args=p.parse_args()
    require(bool(args.checkpoint_in)==bool(args.expected_sha),"resume must supply digest")
    state=load(args.checkpoint_in,args.expected_sha) if args.checkpoint_in else new()
    require(state["cursor"]<args.stop<=N,"stop must advance within dataset")
    events=[]
    while state["cursor"]<args.stop:
        state,event=tick(state);events.append(event)
    digest=write(args.checkpoint_out,envelope(state))
    trace=write(args.trace_out,events)
    print(json.dumps({"checkpoint_sha256":digest,"trace_sha256":trace,"cursor":state["cursor"],"slot":state["slot"],"optimizer_step":state["optimizer_step"],"first_batch":events[0]["batch_id"],"last_batch":events[-1]["batch_id"]},sort_keys=True))

if __name__=="__main__": main()
