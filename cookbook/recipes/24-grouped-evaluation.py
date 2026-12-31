import hashlib, json, math, statistics, pathlib, sys
from fractions import Fraction
# Synthetic crossed repeated-measurements. No model weights or training corpus.
# Each group has a latent offset; repeated observations are dependent.
groups=24
repeats=8
rows=[(g,r, ((g*17)%29)-14 + Fraction(((r*3)%7)-3,10)) for g in range(groups) for r in range(repeats)]
def evaluate(train,test):
    ids={g for g,_,_ in train}
    avg=sum((y for _,_,y in train),Fraction())/len(train)
    means={g:sum((y for k,_,y in train if k==g),Fraction())/sum(k==g for k,_,_ in train) for g in ids}
    errors=[(y-means.get(g,avg))**2 for g,_,y in test]
    baseline=[(y-avg)**2 for _,_,y in test]
    return {"train_rows":len(train),"test_rows":len(test),"shared_groups":len(ids & {g for g,_,_ in test}),"mean_squared_error":str(sum(errors,Fraction())/len(errors)),"rmse":round(math.sqrt(float(sum(errors,Fraction())/len(errors))),8),"global_mean_rmse":round(math.sqrt(float(sum(baseline,Fraction())/len(baseline))),8)}
rowwise=evaluate([x for x in rows if x[1]<6],[x for x in rows if x[1]>=6])
groupwise=[evaluate([x for x in rows if x[0]%3!=f],[x for x in rows if x[0]%3==f]) for f in range(3)]
if rowwise["shared_groups"]!=24 or any(x["shared_groups"]!=0 for x in groupwise):raise RuntimeError("split contract failed")
if any(x["rmse"]!=x["global_mean_rmse"] for x in groupwise):raise RuntimeError("unexpected transfer")
report={"schema":"szl.owner.synthetic.grouped-evaluation-study.v1","status":"RESEARCH_ONLY","rows":len(rows),"groups":groups,"repeats":repeats,"rowwise":rowwise,"groupwise_folds":groupwise,"source_ref":"a29f593650652c0fecbc4c31b9459c25d8fd12e3","source_blob":"2f4f414bd55e99f5e560a5b93477a5b313beb81f","scope":"Synthetic repeated-observation split comparison; not a claim about deployed model quality."}
print(json.dumps(report,sort_keys=True,separators=(",",":")))
