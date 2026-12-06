"""Aggregate Brier-refinement results with the fixed-pool task bootstrap."""
import argparse
import json
from pathlib import Path
from statistics import fmean

from pool_summaries import interval


NEW = ("BR_pure","BR_mix")
METRICS = ("err","cal_nll","cal_brier")
CONTRASTS = (("ts_brier","BR_pure"),("ts_brier","BR_mix"),("BR_pure","ts_nll"),
             ("BR_mix","ts_nll"),("BR_pure","S_berta"))
SOURCE = dict(
    pytabkit="https://github.com/dholzmueller/pytabkit/blob/2b32e9fd/pytabkit/models/training/metrics.py#L425-L446",
    probability_path="https://github.com/dholzmueller/probmetrics/blob/ecb2700e/probmetrics/distributions.py#L126-L137",
    fit="https://github.com/dholzmueller/probmetrics/blob/ecb2700e/probmetrics/calibrators.py#L88-L147",
    mixture="https://github.com/dholzmueller/probmetrics/blob/ecb2700e/probmetrics/calibrators.py#L558-L581",
    refinement="https://github.com/dholzmueller/probmetrics/blob/ecb2700e/probmetrics/metrics.py#L527-L569",
)


def summarize(rows,domain):
    assert len({(r["task"],r["seed"]) for r in rows}) == len(rows) == (30 if domain=="vision" else 18)
    summary={}
    for scope,first in rows[0]["scopes"].items():
        row=lambda r:r["scopes"][scope]
        result={}
        for method in first:
            result[method]={
                field:{k:fmean(row(r)[method][field][k] for r in rows) for k in first[method][field]}
                for field in ("means","berta_deploy")
            }
        agreement={}
        for method in NEW:
            by_ref={}
            for ref in ("ts_brier","ts_nll"):
                counts=[(row(r)[method]["agreement"][ref],len(row(r)[method]["picks"])) for r in rows]
                by_ref[ref]=dict(n_panels=len(counts),all_picks_same_panels=sum(a==b for a,b in counts),
                                 any_pick_same_panels=sum(a>0 for a,b in counts),
                                 same_picks=sum(a for a,_ in counts),n_picks=sum(b for _,b in counts))
            agreement[method]=by_ref
        contrasts={}
        for a,b in CONTRASTS:
            d=contrasts[f"{a} - {b}"]={
                metric:interval(rows,lambda r:row(r)[a]["means"][metric]-row(r)[b]["means"][metric])
                for metric in METRICS
            }
        summary[scope]=dict(methods=result,agreement=agreement,contrasts=contrasts)
    return dict(panels=rows,summary=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("vision",type=Path)
    p.add_argument("llm",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    result=dict(sources=SOURCE,numeric_protocol={
        "input":"log(softmax(raw_logits) + 1e-30); vision archived logits and LLM valid options only",
        "fit":"NLL on full validation set; 30 bisections in log-beta [-16,16]; zero derivative advances lower bound",
        "BR_pure":"multiclass Brier after TS, no mixture (ablation)",
        "BR_mix":"source Brier-Ref, multiclass Brier after TS then uniform mixture on full validation (N=n_val)",
        "deployment":"standard columns use the fixed-pool temperature range; Berta deployment adds source wide-TS pure and mixed columns",
        "reference":"TS-Brier/TS-NLL/S_berta reuse the recorded fixed-pool choices and standard deployment outcomes",
        "floating_point":"NumPy float64 on archived inputs, mirrors pinned calibration/scoring operations",
        "bootstrap":{"unit":"task, seeds averaged first","resamples":10000,"seed":20261202},
        "n_training_updates":0,"gpu":False,
    })
    for d,f in (("vision",a.vision),("llm",a.llm)):
        result[d]=summarize(json.loads(f.read_text()),d)
    a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
