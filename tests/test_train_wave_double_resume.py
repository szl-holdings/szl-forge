"""Exercise exact supplied Forge manifest/pointer code with separate synthetic state gates."""
import copy
import json
import pathlib
import tempfile
import sys
import hashlib

import importlib.util
import subprocess
import unittest

TESTS=pathlib.Path(__file__).resolve().parent
ROOT=TESTS.parent

def _load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:
        raise RuntimeError("required canonical Forge source missing")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Read the repository implementation in place; evidence records the baseline digest.
forge=_load("szl_forge_manifest_for_fixture",ROOT/"training/checkpoint_manifest.py")
TRAIN=_load("szl_forge_train_for_fixture",ROOT/"training/train_wave.py")
FORGE_SHA=hashlib.sha256((ROOT/"training/checkpoint_manifest.py").read_bytes()).hexdigest()
TRAIN_SHA=hashlib.sha256((ROOT/"training/train_wave.py").read_bytes()).hexdigest()
c=_load("szl_synthetic_resume_canary",TESTS/"_szl_synthetic_resume_canary.py")

def need(test,message):
    if not test:
        raise RuntimeError(message)

def read(p): return json.loads(p.read_bytes())

def run(work,label,stop,src=None,sha=None):
    ck=work/(label+".json");trace=work/(label+".trace.json")
    cmd=[sys.executable,*(["-O"] if sys.flags.optimize else []),str(TESTS/"_szl_synthetic_resume_canary.py"),"--stop",str(stop),"--checkpoint-out",str(ck),"--trace-out",str(trace)]
    if src is not None:
        cmd += ["--checkpoint-in",str(src),"--expected-sha",str(sha)]
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=5)
    need(p.returncode==0,f"{label}: {p.stderr}")
    return ck,trace,json.loads(p.stdout)

JOB="synthetic-double-resume-no-authority"
RECIPE=c.sha(c.canonical(c.identities()))
def fields(cursor, parent):
    # Forge step identifies optimizer steps here (not microbatch count).
    return {"step":cursor//c.ACC,"job_id":JOB,"recipe_sha256":RECIPE,"parent_checkpoint_sha256":parent}

def reject(test,msg):
    if not test: raise ValueError(msg)

def select(out,manifest_digest,cursor,parent):
    """Forge authenticates declared byte set; separate contract binds semantic lineage."""
    chosen,reason=forge.select_verified_resume(out,job_id=JOB,recipe_sha256=RECIPE)
    reject(chosen is not None and reason=="VERIFIED","FORGE_"+reason)
    # Exercise actual launcher resume selection; no model/load/provider calls.
    launch_selected=TRAIN._select_resume_checkpoint(out,True,job_id=JOB,recipe_sha256=RECIPE)
    reject(launch_selected==chosen,"TRAIN_WAVE_SELECTION_MISMATCH")
    verified,why=forge.verify_checkpoint(chosen,job_id=JOB,recipe_sha256=RECIPE)
    reject(verified,"FORGE_"+why)
    raw=(chosen/forge.MANIFEST).read_bytes()
    pointer=c.strict_float_free((out/forge.POINTER).read_bytes())
    doc=c.strict_float_free(raw)
    reject(type(pointer) is dict and set(pointer)=={"schema","checkpoint","manifest_sha256"} and pointer["schema"]=="szl.forge.checkpoint-pointer/v1","POINTER_SCHEMA")
    reject(c.sha(raw)==manifest_digest and pointer["manifest_sha256"]==manifest_digest,"MANIFEST_PIN_MISMATCH")
    reject(set(doc)=={"schema","checkpoint","step","job_id","recipe_sha256","parent_checkpoint_sha256","files"},"MANIFEST_FIELDS")
    reject(type(doc["step"]) is int and doc["step"]==cursor//c.ACC,"OPTIMIZER_STEP_MISMATCH")
    reject(doc["parent_checkpoint_sha256"]==parent,"PARENT_MANIFEST_MISMATCH")
    reject(chosen.name==f"checkpoint-{cursor}" and set(doc["files"])=={"state.json","state.trace.json"},"CHECKPOINT_CONTRACT_FILE_SET")
    state_path=chosen/"state.json"
    state_sha=doc["files"]["state.json"]["sha256"]
    # Actual synthetic state loader checks envelope, source/config/dataset/order,
    # pending gradient, optimizer/scheduler counters, cursor and RNG bounds.
    state=c.load(state_path,state_sha)
    reject(state["cursor"]==cursor,"CURSOR_PIN_MISMATCH")
    return state_path,state_sha,{"forge_selection":reason,"forge_verification":why,"train_wave_selection":"MATCH","manifest_sha256":manifest_digest,"checkpoint_sha256":state_sha,"parent_manifest_sha256":parent,"cursor":cursor,"optimizer_step":state["optimizer_step"],"accumulation_slot":state["slot"]}

def case_dir(root,label,cursor=5):
    out=root/label;out.mkdir()
    d=out/f"checkpoint-{cursor}";d.mkdir()
    return out,d

def make_case(root,label,original,mutate=lambda x:x,override=None,cursor=5,parent=None):
    out,d=case_dir(root,label,cursor)
    (d/"state.json").write_bytes(c.canonical(mutate(copy.deepcopy(original))))
    (d/"state.trace.json").write_bytes(b"[]")
    f=fields(cursor,parent)
    if override:f.update(override)
    digest=forge.commit_manifest(d,f)
    return out,d,digest

def expected_reject(out,digest,cursor,parent):
    try: select(out,digest,cursor,parent)
    except ValueError as exc: return str(exc)
    raise RuntimeError("invalid checkpoint accepted by integrated selector")

def main():
    with tempfile.TemporaryDirectory(prefix="forge-double-resume-") as td:
        w=pathlib.Path(td)
        ref,rt,rr=run(w,"full",18)
        out=w/"live";out.mkdir()
        c1=out/"checkpoint-5";c1.mkdir()
        a,at,ar=run(c1,"state",5)
        m1=forge.commit_manifest(c1,fields(5,None))
        a_path,a_sha,first=select(out,m1,5,None)
        need(a_path==a and a_sha==ar["checkpoint_sha256"],"selected first checkpoint differs")
        c2=out/"checkpoint-11";c2.mkdir()
        b,bt,br=run(c2,"state",11,a_path,a_sha)
        m2=forge.commit_manifest(c2,fields(11,m1))
        b_path,b_sha,second=select(out,m2,11,m1)
        need(b_path==b and b_sha==br["checkpoint_sha256"],"selected second checkpoint differs")
        d,dt,dr=run(w,"third",18,b_path,b_sha)
        reference=read(rt); combined=read(at)+read(bt)+read(dt)
        need(reference==combined,"ordered events differ")
        need(ref.read_bytes()==d.read_bytes(),"final checkpoint differs")
        need(first["accumulation_slot"]==second["accumulation_slot"]==2,"not mid-accumulation")
        need(len(set(x["batch_id"] for x in combined))==18,"batch loss or repeat")
        controls={}
        def negative(label,original,mutate=lambda x:x,override=None,change=None,expected=None,force_pin=None,expected_parent=None):
            o,ck,m=make_case(w,label,original,mutate,override)
            if change:change(o,ck)
            got=expected_reject(o,force_pin or m,5,expected_parent)
            need(expected is None or expected in got,f"{label}: unexpected rejection {got}")
            raw_select,raw_reason=forge.select_verified_resume(o,job_id=JOB,recipe_sha256=RECIPE)
            controls[label]={"integrated":got,"forge_manifest_result":raw_reason,"forge_selected":raw_select is not None}
        baseline=read(a)
        negative("tampered_state_bytes",baseline,change=lambda o,d:(d/"state.json").write_bytes(b"{}"),expected="BYTES_MISMATCH")
        negative("unexpected_file",baseline,change=lambda o,d:(d/"extra").write_bytes(b"extra"),expected="FILE_SET_MISMATCH")
        negative("pointer_digest",baseline,change=lambda o,d:(o/forge.POINTER).write_bytes(c.canonical({"schema":"szl.forge.checkpoint-pointer/v1","checkpoint":d.name,"manifest_sha256":"f"*64})),expected="POINTER_DIGEST_MISMATCH")
        negative("pointer_schema",baseline,change=lambda o,d:(o/forge.POINTER).write_bytes(c.canonical({"schema":"wrong","checkpoint":d.name,"manifest_sha256":c.sha((d/forge.MANIFEST).read_bytes())})),expected="POINTER_SCHEMA")
        negative("wrong_job",baseline,override={"job_id":"other"},expected="JOB_MISMATCH")
        negative("wrong_recipe",baseline,override={"recipe_sha256":"f"*64},expected="RECIPE_MISMATCH")
        negative("wrong_parent",baseline,override={"parent_checkpoint_sha256":"f"*64},expected="PARENT_MANIFEST_MISMATCH")
        negative("wrong_step",baseline,override={"step":999},expected="OPTIMIZER_STEP_MISMATCH")
        negative("step_bool",baseline,override={"step":True},expected="OPTIMIZER_STEP_MISMATCH")
        negative("stale_pin",baseline,force_pin="f"*64,expected="MANIFEST_PIN_MISMATCH")
        negative("model_only",baseline,mutate=lambda x:{"schema":"model-export","model":x["state"]["w"]},expected="envelope incomplete")
        def remove(k):
            def edit(x):
                del x["state"][k]
                return x
            return edit
        for fld in ("cursor","pending","rng","velocity","scheduler_step","optimizer_step","slot","w"):
            negative("missing_"+fld,baseline,mutate=remove(fld),expected="state fields")
        def wrong_dataset(x):
            x["identity"]["dataset_sha256"]="f"*64;return x
        negative("wrong_dataset",baseline,mutate=wrong_dataset,expected="identity mismatch")
        def wrong_cursor(x):
            x["state"]["cursor"]=4;return x
        negative("wrong_cursor",baseline,mutate=wrong_cursor,expected="slot mismatch")
        # Demonstrate byte-valid, semantic-shape-valid stale RNG still divergent.
        stale=read(b);stale["state"]["rng"]=c.SEED
        s_out,s_d,s_m=make_case(w,"stale_rng",stale,cursor=11,parent=m1)
        s_path,s_sha,s_receipt=select(s_out,s_m,11,m1)
        bad,badtrace,_=run(w,"stale_rng_end",18,s_path,s_sha)
        need(read(badtrace)!=read(dt) and bad.read_bytes()!=ref.read_bytes(),"stale RNG must diverge")
        updates=[e["update"] for e in combined if e["update"] is not None]
        need([u["step"] for u in updates]==list(range(1,7)),"optimizer trace incomplete")
        return {"schema":"szl.synthetic.forge-bound-double-resume/v1","scope":"CPU_ONLY_EXACT_RATIONAL_SYNTHETIC_CANARY","authority":"NONE","python":sys.version.split()[0],"forge_checkpoint_manifest_sha256":FORGE_SHA,"forge_train_wave_sha256":TRAIN_SHA,"source_identity":c.identities(),"recipe_sha256":RECIPE,"job_id":JOB,"checkpoint_bindings":[first,second],"selected_pointer_chain_verified":True,"actual_train_wave_selector_verified":True,"trace_equal":True,"final_checkpoint_bytes_equal":True,"final_checkpoint_sha256":dr["checkpoint_sha256"],"trace_sha256":c.sha(c.canonical(reference)),"batch_ids":[e["batch_id"] for e in combined],"optimizer_updates":updates,"negative_controls":controls,"rehash_stale_rng":{"manifest_verified":s_receipt["forge_verification"]=="VERIFIED","structural_accepted":True,"behavioral_replay_mismatch_detected":True},"limitations":["no PyTorch available; bounded original exact rational simulator","Forge manifest module preserved byte-for-byte; semantic wrapper is a source-only independent proposal, not a Forge modification","reference comparison verifies this fixture only; no independent origin/provenance, signatures, model weights, real training, distributed persistence or release authority"]}
class TestForgeDoubleResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt=main()

    def test_reference_trace_and_final_bytes(self):
        self.assertTrue(self.receipt["trace_equal"])
        self.assertTrue(self.receipt["final_checkpoint_bytes_equal"])
        self.assertEqual(len(set(self.receipt["batch_ids"])),18)
        self.assertEqual(len(self.receipt["optimizer_updates"]),6)

    def test_two_manifest_and_train_wave_resume_bindings(self):
        first,second=self.receipt["checkpoint_bindings"]
        self.assertEqual([first["cursor"],second["cursor"]],[5,11])
        self.assertEqual([first["accumulation_slot"],second["accumulation_slot"]],[2,2])
        self.assertIsNone(first["parent_manifest_sha256"])
        self.assertEqual(second["parent_manifest_sha256"],first["manifest_sha256"])
        self.assertEqual([first["train_wave_selection"],second["train_wave_selection"]],["MATCH","MATCH"])

    def test_invalid_manifest_and_semantic_states(self):
        controls=self.receipt["negative_controls"]
        self.assertEqual(len(controls),21)
        self.assertTrue(all(v["integrated"] for v in controls.values()))

    def test_rehashed_state_behavioral_mismatch(self):
        stale=self.receipt["rehash_stale_rng"]
        self.assertTrue(stale["manifest_verified"])
        self.assertTrue(stale["behavioral_replay_mismatch_detected"])

    def test_no_release_authority(self):
        self.assertEqual(self.receipt["authority"],"NONE")

if __name__=="__main__":
    if sys.argv[1:]==["--receipt"]:
        print(json.dumps(main(),sort_keys=True,indent=2))
    else:
        unittest.main()

