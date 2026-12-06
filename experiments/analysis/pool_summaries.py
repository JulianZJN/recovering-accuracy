"""Combine cached panel outputs into the three analysis files and provenance."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from math import exp
from pathlib import Path
from statistics import fmean

import numpy as np


HERE=Path(__file__).resolve().parent
def interval(rows,fn):
    tasks=defaultdict(list)
    for r in rows:
        tasks[r["task"]].append(fn(r))
    units=np.array([fmean(tasks[t]) for t in sorted(tasks)])
    samples=units[np.random.default_rng(20261202).integers(0,len(units),(10000,len(units)))].mean(1)
    samples.sort()
    return dict(mean=float(units.mean()),ci95=[float(samples[250]),float(samples[9750])],
                task_means=dict(zip(sorted(tasks),units.tolist())))


def stage_a(base, out):
    def write(name, data):
        (out/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    mixture,tail={},{}
    pairs=(("ts_brier","S_mix2f"),("ts_brier","S_berta"),("S_berta","ts_nll"),("S_mix2f","ts_nll"),("S_insample_ts","ts_nll"))
    for domain,source in base.items():
        rows=source["rows"]
        summary={}
        for scope in rows[0]["comparison"]:
            means=lambda r,m: r["comparison"][scope][m]["means"]
            methods=list(rows[0]["comparison"][scope])
            contrasts={}
            for a,b in pairs:
                contrasts[f"{a} - {b}"]={v:interval(rows,lambda r:means(r,a)[v]-means(r,b)[v]) for v in ("err","cal_nll","cal_brier")}
            summary[scope]=dict(methods={m:{v:fmean(means(r,m)[v] for r in rows) for v in means(rows[0],m)}
                                         for m in methods},contrasts=contrasts,
                                n_changed_states={m:sum(r["comparison"][scope][m]["changed_from_ts_nll"] for r in rows) for m in methods})
        mixture[domain]=dict(anchor=source["anchor"],summary=summary,panels=[{k:r[k] for k in ("task","seed","comparison")} for r in rows])
        tr=[dict(task=r["task"],seed=r["seed"],**r["tail"]) for r in rows]
        kinds={k:[r for r in tr if not r["same_state"] and r["same_config"]==v] for k,v in (("different_config",False),("same_config_other_epoch",True))}
        tail[domain]=dict(n_panels=len(tr),same_state=sum(r["same_state"] for r in tr),summary={
            k:dict(n=len(v),flip_1=sum(r["curve"][0]["flip"] for r in v),flip_2=sum(r["curve"][1]["flip"] for r in v),
                   classifications=Counter(r["classification"] for r in v)) for k,v in kinds.items()},panels=tr)
    write("model_selection_summary",mixture)
    write("aligned_tail",tail)
    rows=[{k:r[k] for k in ("task","seed","retention")} for r in base["vision"]["rows"]]
    summary={}
    for key in ("2_8","5_8","8_1","12_2"):
        block={}
        item=lambda r,m,s:r["retention"][key][m][s]
        for s in ("S_rep","S_reach","S_surv"):
            v=lambda r,m,n:item(r,m,s)["oracle"] if n=="oracle" else item(r,m,s)["returns"][n]["err"]
            block[s]={n:{m:interval(rows,lambda r:v(r,m,n)) for m in ("raw_nll","brier")} for n in ("oracle","raw_nll","ts_nll","brier","error_latest")}
            for n,stats in block[s].items():
                stats["raw_minus_brier_history"]=interval(rows,lambda r:v(r,"raw_nll",n)-v(r,"brier",n))
        gains={}
        for m,n,s in product(("raw_nll","brier"),("raw_nll","ts_nll","brier","error_latest"),("S_rep","S_reach")):
            g=interval(rows,lambda r:item(r,m,"S_surv")["returns"][n]["err"]-item(r,m,s)["returns"][n]["err"])
            gains[f"{m}:{n}:{s}"]=g
        summary[key]=dict(budget=rows[0]["retention"][key]["budget"],returns=block,retention_gains=gains)
    rank={}
    for k in ("raw_to_error_recovery","retention_error"):
        seq=sorted([(r["retention"]["sh_5_10_20"][k],r["task"],r["seed"]) for r in rows],key=lambda x:(-x[0],*x[1:]))
        idx=next(i for i,r in enumerate(seq) if r[1:]==("dtd",0))
        rank[k]=dict(value=seq[idx][0],rank=1+sum(v>seq[idx][0]+1e-10 for v,_,_ in seq),n=len(seq),
                     mean=fmean(x[0] for x in seq))
    write("retention_replay",dict(panels=rows,summary=summary,dtd_seed0_in_sh=rank))



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vision", type=Path, required=True)
    p.add_argument("--language", type=Path, required=True)
    p.add_argument("--vision-scopes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    def read(path):
        return json.loads(path.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    stage_a({"vision":read(a.vision), "llm":read(a.language)},a.out)
    v = read(a.vision_scopes)["panel_results"]
    def delta(r,k):
        return r["panel_hh"][k]["ts_brier_nllfit"]["err"]-r["panel_hh"][k]["ts_nll"]["err"]
    h, e, m = "homo_4_same_backbone", "hetero_4_same_recipe", "hetero_4_mixed_recipe"
    composition = {k:interval(v,lambda r:delta(r,k)) for k in (h,e,m)}
    composition["interaction_hetero_minus_homo"] = interval(v,lambda r:delta(r,e)-delta(r,h))
    (a.out/"pool_composition.json").write_text(json.dumps({"matched_pool_composition":composition},indent=2)+"\n")


if __name__ == "__main__":
    main()
