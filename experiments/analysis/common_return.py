"""Calibrate validation caches, freeze common picks, then join held-out outcomes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

def load(path):
    return json.loads(path.read_text())


def atomic(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


METHODS=("error_latest","brier","ts_nll","ts_brier")


def score_cell(arg):
    from archive_scores import fit_beta_nll, split_folds
    from pool_scores import losses

    out,cell=arg
    rows=cell["rows"]
    with np.load(out/"val"/f"{cell['cell']}.npz",allow_pickle=False) as f:
        assert list(f["checkpoints"])==[r["checkpoint"] for r in rows]
        z,y=f["logits"],f["labels"]
    fold=split_folds(y)
    scores=[]
    for r,x in zip(rows,z,strict=True):
        xf=x.astype(np.float64)
        nll,br,wrong=losses(xf,y)
        assert int(wrong.sum())==round(r["recorded"]["val_error"]*len(y))
        oof_nll,oof_br=np.empty((2,len(y)),dtype=np.float64)
        betas=[]
        for i in (0,1):
            train=fold!=i
            xt=xf[train]
            xt-=xt.max(axis=1,keepdims=True)
            beta=fit_beta_nll(xt,xt[np.arange(len(xt)),y[train]])
            betas.append(beta)
            oof_nll[~train],oof_br[~train],_=losses(xf[~train],y[~train],beta)
        scores.append(dict(checkpoint=r["checkpoint"],error_count=int(wrong.sum()),raw_nll=float(nll.mean()),
                           brier=float(br.mean()),ts_nll=float(oof_nll.mean()),ts_brier=float(oof_br.mean()),betas=betas))
    def key(pair,rule):
        r,s=pair
        if rule=="brier":
            return s["brier"],r["config_id"],r["epoch"]
        col="error_count" if rule=="error_latest" else rule
        return s[col],-r["epoch"],r["config_id"]
    picks={rule:min(zip(rows,scores,strict=True),key=lambda pair:key(pair,rule))[0] for rule in METHODS}
    print(f"CAL {cell['cell']}: {len(rows)} states",flush=True)
    return cell["cell"],dict(picks=picks,scores=scores)


def freeze(root,out,workers):
    cells=[c for shard in load(out/"plan.json") for c in shard]
    assert len(cells)==84
    with ProcessPoolExecutor(max_workers=workers) as pool:
        states=dict(pool.map(score_cell,[(out,c) for c in cells]))
    e=load(out/"paired_validation_error_returns.json")["pairs"]
    b=load(out/"paired_brier_returns.json")["pairs"]
    seven=load(out/"additional_brier_scores.json")["records"]
    assert len(e)==len(b)==42 and len(seven)==7
    b_by_cell={x["raw_history"]["cell"]:x for x in b}
    seven_errors={(cell,s["checkpoint"]):s["metrics"]["val_error"] for s in seven for cell in (s["raw_cell"],s["error_cell"])}
    test_scores={}
    pair_specs=[]
    keep=lambda c,r: (c,r["checkpoint"])

    def record(key,err):
        assert err is not None
        np.testing.assert_allclose(test_scores.setdefault(key,err),err,rtol=0.,atol=1e-8,err_msg=str(key))

    anchor_totals={m:[[],[]] for m in ("error_latest","brier")}
    for p in e:
        pb=b_by_cell[p["raw_cell"]]
        entry=dict(task=p["dataset"],proposer=p["proposer"],backbone=p["backbone"],seed=p["seed"],sides=[])
        for side_index,side in enumerate(("raw","error")):
            c=p[f"{side}_cell"]
            bp=pb[f"{side}_history"]
            ep=p[f"{side}_history_choice"]
            assert c==bp["cell"]
            outcome=bp["test_error"]
            if outcome is None:
                outcome=seven_errors[c,bp["checkpoint"]]
            for mode,key,score in (("error_latest",ep["checkpoint"],ep["heldout_error"]),("brier",bp["checkpoint"],outcome)):
                pick=states[c]["picks"][mode]["checkpoint"]
                assert pick==key,(mode,c,pick,key)
                record((c,key),score)
                anchor_totals[mode][side_index].append(score)
            saved=load(root/c/"summary.json")["selections"]
            for item in saved.values():
                if "final_metrics" in item:
                    record(keep(c,item["row"]),item["final_metrics"]["val_error"])
            entry["sides"].append(dict(cell=c,native_error=bp["native_error"],picks=states[c]["picks"]))
        pair_specs.append(entry)
    anchors={rule:[100*float(np.mean(v)) for v in vals] for rule,vals in anchor_totals.items()}
    assert [round(x,4) for x in anchors["error_latest"]]==[12.3211,12.3201]
    assert [round(x,4) for x in anchors["brier"]]==[13.0367,12.7401]
    missing=[]
    need=set()
    for pair in pair_specs:
        for side in pair["sides"]:
            for row in side["picks"].values():
                key=keep(side["cell"],row)
                if key not in need and key not in test_scores:
                    missing.append(dict(cell=key[0],row=row))
                need.add(key)
    atomic(out/"calibrated_states.json",states)
    atomic(out/"selection.json",dict(pairs=pair_specs,missing=missing,n_validation_states=sum(len(c["scores"]) for c in states.values()),
           known=[dict(cell=c,checkpoint=k,err=test_scores[c,k]) for c,k in sorted(need & test_scores.keys())],anchors=anchors))
    print("Reproduced 84 choices per anchor; test scores still needed:",len(missing),flush=True)


def interval(rows,key):
    vals=np.array([r[key] for r in rows])
    mean=float(vals.mean())
    half=float(t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else None
    tasks=sorted({r["task"] for r in rows})
    cluster=None
    if len(tasks)>1:
        by_task=[np.array([r[key] for r in rows if r["task"]==k]) for k in tasks]
        ids=np.random.default_rng(20261202).integers(len(tasks),size=(10000,len(tasks)))
        reps=np.array([v.sum() for v in by_task])[ids].sum(axis=1)/np.array([len(v) for v in by_task])[ids].sum(axis=1)
        cluster=np.quantile(reps,[.025,.975]).tolist()
    return dict(mean=mean,paired_t95=[mean-half,mean+half] if half is not None else None,task_cluster_bootstrap95=cluster)


def finish(out):
    frozen=load(out/"selection.json")
    results={(r["cell"],r["checkpoint"]):r["err"] for r in frozen["known"]}
    for r in frozen["missing"]:
        c,k=r["cell"],r["row"]["checkpoint"]
        actual=load(out/"test"/f"{c}--{k}.json")
        if actual["training_updates"] != 0:
            raise ValueError("Expected a held-out score from the saved checkpoint.")
        results[c,k]=1.-float(np.float32((actual["n"]-actual["n_errors"])/actual["n"]))
    rows=[]
    groups=defaultdict(list)
    diff=[]
    for pair in frozen["pairs"]:
        native,rerank={},{}
        for m in METHODS:
            raw,ref=pair["sides"]
            k0,k1=[s["picks"][m]["checkpoint"] for s in (raw,ref)]
            a,b=[100*results[s["cell"],k] for s,k in ((raw,k0),(ref,k1))]
            row=dict(selector=m,task=pair["task"],proposer=pair["proposer"],seed=pair["seed"],
                     backbone=pair["backbone"],raw_cell=raw["cell"],error_cell=ref["cell"],raw_pick=k0,error_pick=k1,
                     raw_error_pp=a,error_error_pp=b,I0=100*raw["native_error"]-a,I1=100*ref["native_error"]-b,history=a-b)
            row["net_return"]=row["I0"]-row["I1"]
            rows.append(row)
            for task,prop in (("all","all"),(row["task"],"all"),("all",row["proposer"]),(row["task"],row["proposer"])):
                groups[m,task,prop].append(row)
            rerank[m]=row
        diff.append(dict(task=pair["task"],raw_cell=pair["sides"][0]["cell"],
                         I0_difference=rerank["ts_brier"]["I0"]-rerank["ts_nll"]["I0"]))
    keys=("raw_error_pp","error_error_pp","I0","I1","history","net_return")
    tables=[dict(selector=m,task=k,proposer=p,n=len(rs),pp={x:interval(rs,x) for x in keys}) for (m,k,p),rs in groups.items()]
    by_rule={r["selector"]:r for r in tables if r["task"]==r["proposer"]=="all"}
    for m,anchor in frozen["anchors"].items():
        np.testing.assert_allclose([by_rule[m]["pp"][k]["mean"] for k in keys[:2]],anchor,atol=1e-10,rtol=0)
    d=interval(diff,"I0_difference")
    lo,hi=d["task_cluster_bootstrap95"]
    atomic(out/"common_returns.json",dict(n_pairs=42,n_validation_states=frozen["n_validation_states"],
           new_test_states=len(frozen["missing"]),anchors=frozen["anchors"],rows=rows,tables=tables,
           ts_brier_minus_ts_nll_I0=dict(d,by_pair=diff),training_updates=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","finish"))
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=36)
    a=p.parse_args()
    if a.stage=="freeze":
        freeze(a.root,a.out,a.workers)
    else:
        finish(a.out)
