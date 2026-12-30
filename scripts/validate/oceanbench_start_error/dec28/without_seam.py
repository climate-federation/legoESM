import json, numpy as np
H="/work/bb1596/b381103/diffESM/oceanbench_retrain"; R=H+"/abd92b3274"
P={"start":R+"/before","26Dec params":R+"/oldparams/final","new":R+"/final","26Dec model+params":H+"/67f67cea76/final"}
ref=json.load(open("/work/bb1596/b309178/diffESM/ocean_wb/energy_train/5749e8e3cd/before/energy_eval.json"))["protocol"]
SC,dates=ref["scales"],[str(x) for x in ref["dates"]]
k=[i for i,d in enumerate(dates) if "2020-12-29" in d]; print("index",k,len(dates)); assert len(k)==1
keep=np.arange(32)!=k[0]; K=("mean","var","spec"); X={}
for n,p in P.items():
    d=json.load(open(p+"/energy_eval.json"))["per_date"]
    a=np.array([[r["energy_loss"],np.mean([r["energy_terms"][t]/SC[t] for t in K]),r["deterministic_loss"]] for r in d]); X[n]=a
    print(n,"all",a.mean(0).round(5),"without",a[keep].mean(0).round(5),"that date",a[k[0]].round(5))
for b in ("start","26Dec params","26Dec model+params"):
    print("new vs",b,"% all",(100*(X["new"].mean(0)/X[b].mean(0)-1)).round(2),"% without",(100*(X["new"][keep].mean(0)/X[b][keep].mean(0)-1)).round(2))
    print("   dates not better:",[dates[i] for i in range(32) if X["new"][i,0]>=X[b][i,0] or X["new"][i,2]>=X[b][i,2]])
r=json.load(open(R+"/final/energy_eval.json"))["per_date"][0]; print({q:(v if not isinstance(v,(list,dict)) else type(v).__name__+str(len(v))) for q,v in r.items()})
