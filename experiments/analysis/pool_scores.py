"""Score fixed candidate pools from archived predictions on CPU."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from pool_inputs import vision_artifacts


ANCHORS = ("raw_nll", "brier", "ts_nll", "ts_brier", "error_latest")
METHODS = (*ANCHORS, "S_mix2f", "S_berta", "S_insample_ts")
TASKS = ("cars", "cifar100", "dermamnist", "dtd", "eurosat", "gtsrb", "pets", "resisc45", "stl10", "sun397")
SETTINGS = ((2,8), (5,8), (8,1), (12,2))


def load(path):
    return json.loads(path.read_text())


def nll_beta_log(x, y):
    rows = np.arange(len(y))
    target = x[rows, y]
    valid = np.isfinite(x)
    grad_x = np.where(valid, x, 0.)
    lo, hi = -16., 16.
    for _ in range(30):
        b = (lo+hi)/2
        e = np.exp(np.exp(b)*x)
        g = np.mean(np.einsum("ij,ij->i", e, grad_x)/e.sum(axis=1)-target)
        if g < 0:
            lo = b
        else:
            hi = b
    return float(np.exp((lo+hi)/2))


def losses(x, y, beta=1., n=None):
    x = np.asarray(x, dtype=np.float64)
    x = beta*(x-x.max(axis=1, keepdims=True))
    e = np.exp(x)
    norm = e.sum(axis=1)
    iy = np.arange(len(y)), y
    if n is None:
        logpy = x[iy]-np.log(norm)
        p = e / norm[:,None]
    else:
        valid = np.isfinite(x)
        p = (n*e/norm[:,None]+valid/valid.sum(axis=1,keepdims=True))/(n+1)
        logpy = np.log(p[iy])
    brier = 1 + np.einsum("ij,ij->i",p,p)-2*p[iy]
    return -logpy, brier, x.argmax(axis=1)!=y


def record(x, y, folds, fit_beta=None, archived=None):
    x = np.asarray(x,dtype=np.float64)
    x -= x.max(axis=1,keepdims=True)
    raw, br, err = losses(x,y)
    if archived is None:
        fit = lambda xx, yy: fit_beta(xx, xx[np.arange(len(yy)),yy])
        betas = [fit(x[folds!=f],y[folds!=f]) for f in (0,1)]
        deployment = fit(x,y)
    else:
        betas = archived["held_fold_betas"]
        deployment = archived["beta_star"]
    oof, oof_br, oof_mix = np.empty((3,len(y)))
    for f,beta in enumerate(betas):
        mask = folds==f
        oof[mask], oof_br[mask], _ = losses(x[mask],y[mask],beta)
        oof_mix[mask] = losses(x[mask],y[mask],beta,int((~mask).sum()))[0]
    wide = nll_beta_log(x,y)
    mixed, _, _ = losses(x,y,wide,len(y))
    insample, _, _ = losses(x,y,wide)
    scores = dict(zip(METHODS,map(float,(raw.mean(),br.mean(),oof.mean(),oof_br.mean(),100*err.mean(),oof_mix.mean(),mixed.mean(),insample.mean()))))
    return dict(scores=scores,beta=deployment,wide_beta=wide,val_n=len(y),oof=oof,wrong=err)


def pick(states, keys, method):
    return min(keys,key=lambda k: ((states[k]["scores"][method],-k[1],k[0]) if method=="error_latest"
                                   else (states[k]["scores"][method],k[0],k[1])))


def aligned_tail(states, left, right):
    a,b = states[left],states[right]
    result = dict(ts_nll=left,ts_brier=right,same_state=left==right,same_config=left[0]==right[0])
    for name,s in (("ts_nll_metrics",a),("ts_brier_metrics",b)):
        result[name] = dict(**s["test"],val_err_pp=s["scores"]["error_latest"],
                            correct_oof_nll=float(s["oof"][~s["wrong"]].mean()) if (~s["wrong"]).any() else None,
                            wrong_oof_nll=float(s["oof"][s["wrong"]].mean()) if s["wrong"].any() else None)
    if left==right:
        return result
    d = b["oof"]-a["oof"]
    order = np.argsort(-np.maximum(a["oof"],b["oof"]),kind="stable")
    cumulative = np.cumsum(d[order])
    total = float(cumulative[-1])
    assert total >= -3e-5, total
    def item(q):
        n = max(1,round(len(d)*q/100))
        s = float(cumulative[n-1])
        return dict(percent=q,n=n,sum=s,share=s/total if total!=0 else None,remaining=total-s,flip=total>0 and total-s<=0)
    curve = [item(q) for q in range(1,101)]
    groups = {}
    for wb,wa in ((1,0),(0,1),(1,1),(0,0)):
        m = (b["wrong"]==wb)&(a["wrong"]==wa)
        s = float(d[m].sum())
        groups[f"tb_{wb}_ts_{wa}"] = dict(n=int(m.sum()),sum=s,share=s/total if total!=0 else None)
    first = next((x["percent"] for x in curve[:99] if x["flip"]),None)
    label = "rare_tail" if first is not None and first<=2 else ("broadband" if first is None or first>10 else "intermediate")
    return dict(result,G=total,curve=curve,first_flip_pct=first,classification=label,correctness=groups)


def policies(states,groups):
    return {scope:{m:[pick(states,g,m) for g in collections] for m in METHODS}
            for scope,collections in groups.items()}


def replay(states,t=None,k=None,monitor="raw_nll"):
    cands = sorted({c for c,_ in states})
    def prune(ids,step,keep):
        return sorted(ids,key=lambda c:(states[c,step]["scores"][monitor],c))[:keep]
    if t is None:
        first = prune(cands,5,8)
        last = prune(first,10,3)
        return dict(all_reported=[(c,5) for c in cands]+[(c,10) for c in first]+[(c,20) for c in last],
                    survivor_cap=[(c,20) for c in last])
    last = prune(cands,t,k)
    return dict(S_rep=[(c,t) for c in cands]+[(c,20) for c in last],
                S_reach=[(c,e) for c in cands for e in range(1,t+1)]+[(c,e) for c in last for e in range(t+1,21)],
                S_surv=[(c,20) for c in last])


def summarize_panel(states, selected):
    return {scope:{m:dict(picks=ks,changed_from_ts_nll=sum(x!=y for x,y in zip(ks,row["ts_nll"])),
                          means={metric:fmean(states[k]["test"][metric] for k in ks) for metric in states[ks[0]]["test"]})
                   for m,ks in row.items()} for scope,row in selected.items()}


def vision(arg):
    root, task, seed, reference = arg
    from archive_scores import fit_beta_nll, split_folds

    paths = vision_artifacts(root, task, seed)
    assert len(paths)==24
    states, by_c, by_b = {}, defaultdict(list), defaultdict(list)
    for path in paths:
        j = load(path)
        c = j["run_id"]
        with np.load(path.with_name(f"{c}.logits.npz"), allow_pickle=False) as a:
            xv,yv,xt,yt = (a[name] for name in ("val_logits","val_labels","test_logits","test_labels"))
        folds = split_folds(yv)
        for i,tr in enumerate(j["curves"]):
            key = c,int(tr["epoch"])
            s = record(xv[i],yv,folds,fit_beta_nll)
            s["scores"]["error_latest"] = float(tr["val_err"])
            ln,br,_ = losses(xt[i],yt,s["beta"])
            wl,wb,_ = losses(xt[i],yt,s["wide_beta"],s["val_n"])
            s["test"] = dict(err=float(tr["test_err"]),cal_nll=float(ln.mean()),cal_brier=float(br.mean()),
                             berta_nll=float(wl.mean()),berta_brier=float(wb.mean()))
            states[key]=s
            by_c[c].append(key)
            by_b[j["backbone"]].append(key)
    assert len(states)==480
    groups = dict(within_traj=list(by_c.values()),within_backbone_4=list(by_b.values()),cross_24=[list(states)])
    selected = policies(states,groups)
    comparisons = summarize_panel(states, selected)
    for orig,new in zip(("raw_nll","raw_brier","ts_nll","ts_brier_nllfit","error_latest"),ANCHORS):
        actual = comparisons["cross_24"][new]["means"]["err"]
        assert np.isclose(actual,reference[orig]["test_err_pp"],atol=1e-9,rtol=0),(task,seed,new,actual,reference[orig])
    row = selected["cross_24"]
    tail = aligned_tail(states,row["ts_nll"][0],row["ts_brier"][0])
    err = lambda s: states[s]["test"]["err"]
    ret = {}
    for t,k in SETTINGS:
        ret[f"{t}_{k}"] = dict(budget=24*t+k*(20-t))
        for m in ("raw_nll","brier"):
            ret[f"{t}_{k}"][m] = {name:dict(n=len(keys),oracle=min(map(err,keys)),
                                        returns={r:dict(state=(s:=pick(states,keys,r)),err=err(s))
                                                 for r in ("raw_nll","ts_nll","brier","error_latest")})
                                 for name,keys in replay(states,t,k,m).items()}
    sh = replay(states)
    ret["sh_5_10_20"] = dict(raw_to_error_recovery=err(pick(states,sh["all_reported"],"raw_nll"))-err(pick(states,sh["all_reported"],"error_latest")),
                              retention_error=err(pick(states,sh["survivor_cap"],"error_latest"))-err(pick(states,sh["all_reported"],"error_latest")))
    return dict(task=task,seed=seed,comparison=comparisons,tail=tail,retention=ret)


def llm_panel(arg):
    from archive_scores import split_folds
    from score_inputs import heldout_for_actions
    task,seed,items,folders,ids = arg
    states,by_c,by_b,by_r = {},defaultdict(list),defaultdict(list),defaultdict(list)
    for c,info in sorted(items.items()):
        rows = defaultdict(dict)
        with (folders[c]/"validation.jsonl").open() as f:
            for line in f:
                r=json.loads(line)
                if 32<=r["step"]<=512 and r["step"]%32==0:
                    assert r["id"] not in rows[r["step"]]
                    rows[r["step"]][r["id"]]=(r["option_logprobs"],r["gold"])
        for step in range(32,513,32):
            assert set(rows[step])==set(ids["val"])
            xs,ys=zip(*(rows[step][i] for i in ids["val"]))
            x=np.full((len(ys),max(map(len,xs))),-np.inf)
            for i,z in enumerate(xs):
                x[i,:len(z)]=z
            y=np.asarray(ys)
            old=info["scores"]
            s=record(x,y,split_folds(y),archived=old["beta_curve"][str(step)])
            for orig,new in zip(("raw_NLL","brier","xfit_TS_NLL"),ANCHORS):
                val=old["curves"][orig][str(step)]
                assert np.isclose(s["scores"][new],val,rtol=2e-6,atol=2e-7)
                s["scores"][new]=val
            s["scores"]["error_latest"]=old["curves"]["error_pp"][str(step)]
            key=c,step
            states[key]=s
            by_c[c].append(key)
            p=info["identity"]
            by_b[p["model"]].append(key)
            by_r[p["lr"],p["rank"]].append(key)
    assert len(states)==256 and len(by_c)==16 and len(by_b)==len(by_r)==4
    selected=policies(states,dict(within_trajectory=list(by_c.values()),within_backbone_4=list(by_b.values()),
                                  cross_16=[list(states)],heterogeneous_4_same_recipe=list(by_r.values())))
    keys={k for row in selected.values() for v in row.values() for k in v}
    for c in sorted({c for c,_ in keys}):
        steps=sorted(t for cc,t in keys if cc==c)
        _,result=heldout_for_actions(folders[c]/"heldout.opaque.jsonl",steps,ids["test"],{t:states[c,t]["beta"] for t in steps})
        for t,metrics in result.items():
            states[c,t]["test"]=dict(err=metrics["test_error_pp"],cal_nll=metrics["cal_NLL"],cal_brier=metrics["cal_Brier"])
    row=selected["cross_16"]
    return dict(task=task,seed=seed,comparison=summarize_panel(states,selected),tail=aligned_tail(states,row["ts_nll"][0],row["ts_brier"][0]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("domain",choices=("vision","llm"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--language-splits", type=Path, help="Root of task subdirectories with val/test JSONL splits")
    p.add_argument("--vision-reference",type=Path)
    p.add_argument("--workers",type=int,required=True)
    a=p.parse_args()
    if a.domain=="vision":
        refs = {(r["task"],r["seed"]):r["panel_2x2"]["cross_24"] for r in load(a.vision_reference)["panel_results"]}
        args=[(a.root,t,s,refs[t,s]) for t in TASKS for s in range(3)]
        fn=vision
    else:
        if a.language_splits is None:
            p.error("--language-splits is required for the language archive.")
        from score_inputs import split_ids
        valid=load(a.root/"candidate_score_archive.json")["mc"]["validation"]
        folders={p.name.rsplit("__attempt",1)[0]:p for p in (a.root/"candidates").iterdir()}
        ids=split_ids(a.language_splits)
        groups=defaultdict(dict)
        for c,v in valid.items():
            q=v["identity"]
            groups[q["task"],q["seed"]][c]=v
        args=[(t,s,g,folders,ids[t]) for (t,s),g in sorted(groups.items())]
        fn=llm_panel
    rows=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(fn,args):
            rows.append(r)
            print(a.domain,len(rows),r["task"],r["seed"],flush=True)
    scope = "cross_24" if a.domain=="vision" else "cross_16"
    assert len(rows)==(30 if a.domain=="vision" else 18)
    anchor={m:fmean(r["comparison"][scope][m]["means"]["err"] for r in rows) for m in ANCHORS}
    tmp=a.out.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(anchor=anchor,rows=rows),allow_nan=False))
    tmp.replace(a.out)


if __name__=="__main__":
    main()
