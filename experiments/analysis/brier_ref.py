"""Replay Berta Brier-Ref on frozen predictions, not on model weights."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from score_inputs import llm_split, options
from pool_scores import load, losses, pick


NEW = ("BR_pure", "BR_mix")
REF = ("ts_brier", "ts_nll", "S_berta")
METRICS = ("err", "cal_nll", "cal_brier")
COLUMNS = {"err":"test_err_pp", "cal_nll":"cal_nll", "cal_brier":"cal_brier"}


def source_log_probs(z):
    """Mirror the pinned CategoricalLogits -> CategoricalProbs path, with MC masking."""
    z = np.asarray(z, dtype=np.float64)
    valid = np.isfinite(z)
    z = z-z.max(axis=1,keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1,keepdims=True)
    return np.where(valid,np.log(p+1e-30),-np.inf)


def source_wide_beta(x,y):
    # The pinned bisection sends a zero derivative to the upper-beta half.
    dz = np.where(np.isfinite(x),x,0.)
    target = x[np.arange(len(y)),y].mean()
    lo,hi = -16.,16.
    for _ in range(30):
        b = lo+.5*(hi-lo)
        scores = np.exp(b)*x
        p = np.exp(scores-scores.max(axis=1,keepdims=True))
        p /= p.sum(axis=1,keepdims=True)
        grad = np.sum(dz*p,axis=1).mean()-target
        if grad > 0:
            hi=b
        else:
            lo=b
    return float(np.exp(.5*(lo+hi)))


def brier_pair(x,y,beta,fit_count):
    z = beta*(x-x.max(axis=1,keepdims=True))
    p = np.exp(z)
    p /= p.sum(axis=1,keepdims=True)
    valid = np.isfinite(x)
    uniform=valid/valid.sum(axis=1,keepdims=True)
    mix=(1.-1./(fit_count+1))*p+uniform/(fit_count+1)
    k=np.arange(len(y)),y
    p[k]-=1.
    mix[k]-=1.
    return float(np.square(p).sum(axis=1).mean()),float(np.square(mix).sum(axis=1).mean())


def val_scores(z,y):
    x=source_log_probs(z)
    beta=source_wide_beta(x,y)
    br,br_mix=brier_pair(x,y,beta,len(y))
    return dict(beta=beta,n_val=len(y),scores=dict(BR_pure=br,BR_mix=br_mix))


def test_berta(z,y,val):
    x=source_log_probs(z)
    beta=val["beta"]
    n=val["n_val"]
    b, m=brier_pair(x,y,beta,n)
    pure_nll,_,_=losses(x,y,beta)
    mix_nll,_,_=losses(x,y,beta,n)
    return dict(pure_nll=float(pure_nll.mean()),mixed_nll=float(mix_nll.mean()),pure_brier=b,mixed_brier=m)


def read_csv(path,step):
    panels=defaultdict(dict)
    with gzip.open(path,"rt",newline="") as f:
        for r in csv.DictReader(f):
            q=panels[r["task"],int(r["seed"])]
            key=r["state_id"],int(r[step])
            assert key not in q
            q[key]={m:float(r[c]) for m,c in COLUMNS.items()}
    return panels


def selections(states,groups,panel,metrics):
    assert states.keys()==metrics.keys()
    selected={}
    for scope,sets in groups.items():
        row={m:[pick(states,g,m) for g in sets] for m in NEW}
        for m in REF:
            saved=panel["comparison"][scope][m]
            p=[tuple(k) for k in saved["picks"]]
            assert len(p)==len(sets) and all(k in g for k,g in zip(p,sets,strict=True)),(scope,m)
            row[m]=p
            for metric in METRICS:
                np.testing.assert_allclose(fmean(metrics[k][metric] for k in p),saved["means"][metric],atol=1e-10,rtol=0)
        selected[scope]=row
    return selected


def output_row(panel,states,selected,metrics,deploy):
    result={}
    for scope,row in selected.items():
        result[scope]={}
        for m,p in row.items():
            out=dict(picks=p,
                     means={metric:fmean(metrics[k][metric] for k in p) for metric in METRICS},
                     berta_deploy={metric:fmean(deploy[k][metric] for k in p) for metric in deploy[p[0]]})
            if m in NEW:
                out["validation_brier"]=[states[k]["scores"][m] for k in p]
                out["beta_wide"]=[states[k]["beta"] for k in p]
                out["agreement"]={other:sum(k==j for k,j in zip(p,row[other],strict=True)) for other in ("ts_brier","ts_nll")}
            result[scope][m]=out
    return dict(task=panel["task"],seed=panel["seed"],scopes=result)


def all_picks(selected):
    return {k for row in selected.values() for keys in row.values() for k in keys}


def vision(args):
    from pool_inputs import vision_artifacts

    root,panel,metrics=args
    task,seed=panel["task"],panel["seed"]
    paths = vision_artifacts(root, task, seed, "logits.npz")
    dirs = {p.name.removesuffix(".logits.npz"): p for p in paths}
    assert len(paths) == len(dirs)
    assert len(dirs)==24
    by_c,by_b,states=defaultdict(list),defaultdict(list),{}
    for c,path in sorted(dirs.items()):
        with np.load(path) as f:
            xv,yv=f["val_logits"],f["val_labels"]
        backbone=c.split("__")[1]
        for i,z in enumerate(xv,1):
            k=(c,i)
            states[k]=val_scores(z,yv)
            by_c[c].append(k)
            by_b[backbone].append(k)
    assert len(states)==480
    selected=selections(states,dict(within_traj=list(by_c.values()),within_backbone_4=list(by_b.values()),
                                    cross_24=[list(states)]),panel,metrics)
    needed=defaultdict(list)
    for c,i in all_picks(selected):
        needed[c].append(i)
    deploy={}
    for c,steps in needed.items():
        with np.load(dirs[c]) as f:
            xt,yt=f["test_logits"],f["test_labels"]
        for i in steps:
            deploy[c,i]=test_berta(xt[i-1],yt,states[c,i])
    return output_row(panel,states,selected,metrics,deploy)


def llm(args):
    panel,items,folders,ids,metrics=args
    by_c,by_b,by_r,states=defaultdict(list),defaultdict(list),defaultdict(list),{}
    for c,identity in sorted(items.items()):
        rows=llm_split(folders[c]/"validation.jsonl",ids["val"],"val")
        for t,data in sorted(rows.items()):
            k=(c,t)
            states[k]=val_scores(*options(data,ids["val"]))
            by_c[c].append(k)
            by_b[identity["model"]].append(k)
            by_r[identity["lr"],identity["rank"]].append(k)
    assert len(states)==256
    selected=selections(states,dict(within_trajectory=list(by_c.values()),within_backbone_4=list(by_b.values()),
                                    cross_16=[list(states)],heterogeneous_4_same_recipe=list(by_r.values())),panel,metrics)
    needed=defaultdict(list)
    for c,t in all_picks(selected):
        needed[c].append(t)
    deploy={}
    for c,steps in needed.items():
        rows=llm_split(folders[c]/"heldout.opaque.jsonl",ids["test"],"test")
        for t in steps:
            deploy[c,t]=test_berta(*options(rows[t],ids["test"]),states[c,t])
    return output_row(panel,states,selected,metrics,deploy)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain",choices=("vision","llm"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--language-splits", type=Path)
    p.add_argument("--selection_summary",type=Path,required=True)
    p.add_argument("--states",type=Path,required=True)
    p.add_argument("--workers",type=int,required=True)
    a=p.parse_args()
    panels=load(a.selection_summary)[a.domain]["panels"]
    v=a.domain=="vision"
    metrics=read_csv(a.states,"epoch" if v else "step")
    if v:
        fn=vision
        args=[(a.root,p,metrics[p["task"],p["seed"]]) for p in panels]
    else:
        if a.language_splits is None:
            p.error("--language-splits is required for the language archive.")
        from score_inputs import split_ids
        ids=split_ids(a.language_splits)
        folders={p.name.rsplit("__attempt",1)[0]:p for p in (a.root/"candidates").iterdir()}
        detail=load(a.root/"candidate_score_archive.json")["mc"]["validation"]
        by_panel=defaultdict(dict)
        for c,vrec in detail.items():
            ident=vrec["identity"]
            by_panel[ident["task"],ident["seed"]][c]=ident
        fn=llm
        args=[(p,by_panel[p["task"],p["seed"]],folders,ids[p["task"]],metrics[p["task"],p["seed"]]) for p in panels]
    assert len(metrics)==len(args)==(30 if v else 18)
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for r in pool.map(fn,args):
            results.append(r)
            print(a.domain,len(results),r["task"],r["seed"],flush=True)
    temp=a.out.with_suffix(".part")
    temp.write_text(json.dumps(results,allow_nan=False))
    temp.replace(a.out)


if __name__=="__main__":
    main()
