#!/usr/bin/env python3
"""Render the remaining appendix tables and numeric macros."""
from __future__ import annotations

from argparse import ArgumentParser
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

PRETTY_V = {
    "cars": "Stanford Cars", "cifar100": "CIFAR-100", "dermamnist": "DermaMNIST", "dtd": "DTD",
    "eurosat": "EuroSAT", "gtsrb": "GTSRB", "pets": "Oxford-IIIT Pets", "resisc45": "RESISC45",
    "stl10": "STL-10", "sun397": "SUN397",
}
PRETTY_L = {
    "arc_challenge": "ARC-Challenge", "boolq": "BoolQ", "financial_phrasebank": "Financial PhraseBank",
    "medqa": "MedQA", "openbookqa": "OpenBookQA", "sciq": "SciQ",
}
PROPOSER = {"random_sh": "Random", "smac_rf": "SMAC", "optuna_tpe": "TPE"}


def J(name: str):
    p = DATA / name
    return json.load(gzip.open(p)) if p.suffix == ".gz" else json.loads(p.read_text())


def sg(x: float, d: int = 2) -> str:
    """Signed number in math mode, never printing -0.00."""
    if abs(x) < 0.5 * 10 ** (-d):
        x = 0.0
    return f"${x:+.{d}f}$"


def ci(lo: float, hi: float, d: int = 2, plus: bool = True) -> str:
    def f(v):
        v = 0.0 if abs(v) < 0.5 * 10 ** (-d) else v
        return f"{v:+.{d}f}" if plus else f"{v:.{d}f}"
    return rf"{{\scriptsize$[{f(lo)}, {f(hi)}]$}}"


def pm(d: dict, k: int = 2) -> str:
    lo, hi = d.get("ci95") or d.get("paired_t95")
    m = d["mean"]
    if abs(m) < 0.5 * 10 ** (-k):
        m = 0.0
    return rf"${m:+.{k}f}$\,{{\scriptsize$\pm\,{(hi - lo) / 2:.{k}f}$}}"


def write(name: str, body: str) -> None:
    (TABS / name).write_text(body.strip() + "\n")


NUMBERS: dict[str, str] = {}


def num(name: str, value: str) -> None:
    NUMBERS[name] = value


# ---------------------------------------------------------------------------
def main() -> None:
    global DATA, TABS
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pool-analyses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    DATA, TABS = args.pool_analyses, args.output / "tables"
    TABS.mkdir(parents=True, exist_ok=True)
    selection_summary = J("model_selection_summary.json")
    brier_ref = J("brier_refinement.json")
    tail_summary = J("aligned_tail.json")
    loc = J("temperature_and_smoothing.json")
    vision_design = J("vision_pool_design.json")
    lms = J("language_pool_design.json")
    reg = J("cifar_regimes_and_baselines.json")
    prov = J("pool_composition.json")
    transfers = J("score_transfer_summary.json")
    paired_returns = J("paired_return_summary.json")
    led = J("mechanism_summary.json")
    crossed_returns = J("crossed_returns.json.gz")

    # =======================================================================
    # Table 1: fixed pools
    # =======================================================================
    V = selection_summary["vision"]["summary"]["cross_24"]["methods"]
    L = selection_summary["llm"]["summary"]["cross_16"]["methods"]
    VB = brier_ref["vision"]["summary"]["cross_24"]["methods"]["BR_mix"]["means"]
    LB = brier_ref["llm"]["summary"]["cross_16"]["methods"]["BR_mix"]["means"]
    pc = vision_design["vision_3seed_2x2"]["cross_24"]["paired_contrasts"]
    ve, vn = pc["ts_brier_nllfit_minus_ts_nll_err"], pc["ts_brier_nllfit_minus_ts_nll_cal_nll"]
    le = lms["summary"]["cross_16"]["test_error_pp"]["contrasts"]["xfit_TS_NLL minus TS_Brier_NLLfit"]
    ln = lms["summary"]["cross_16"]["cal_NLL"]["contrasts"]["xfit_TS_NLL minus TS_Brier_NLLfit"]
    # Appendix A: splits
    # =======================================================================
    sp = vision_design["split_sizes"]
    vrows = []
    for tk in sorted(sp, key=lambda k: PRETTY_V[k]):
        n_tr = 1880 if tk == "dtd" else 2000
        n_te = {"dtd": 1880, "dermamnist": 2005}.get(tk, sp[tk]["n_test"])
        vrows.append(f"{PRETTY_V[tk]} & {sp[tk]['n_classes']} & {n_tr:,} & {sp[tk]['n_val']:,} & {n_te:,} \\\\")
    lrows = [("ARC-Challenge", "3--5", "800"), ("BoolQ", "2", "800"), ("Financial PhraseBank", "3", "800"),
             ("MedQA", "4", "800"), ("OpenBookQA", "4", "496"), ("SciQ", "4", "800")]
    lrows = [f"{a} & {b} & 1,000 & 400 & {c} \\\\" for a, b, c in lrows]
    write("tab_app_splits.tex", rf"""
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Vision task & Classes & Train & Validation & Test \\
\midrule
{chr(10).join(vrows)}
\bottomrule
\end{{tabular}}\hfill
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
Language task & Options & Train & Validation & Test \\
\midrule
{chr(10).join(lrows)}
\bottomrule
\end{{tabular}}
""")

    # =======================================================================
    agv = brier_ref["vision"]["summary"]["cross_24"]["agreement"]["BR_mix"]["ts_brier"]
    agl = brier_ref["llm"]["summary"]["cross_16"]["agreement"]["BR_mix"]["ts_brier"]
    num("BrierRefSameVision", f"{agv['all_picks_same_panels']}")
    num("BrierRefSameLanguage", f"{agl['all_picks_same_panels']}")
    same_mix = 0
    for dom, sc in [("vision", "cross_24"), ("llm", "cross_16")]:
        for p in selection_summary[dom]["panels"]:
            c = p["comparison"][sc]
            same_mix += c["S_berta"]["picks"] == c["S_insample_ts"]["picks"]
    num("MixSamePools", f"{same_mix}")
    # Berta's criteria vs ours: largest gap in mean held-out calibrated log-loss (millinats)
    gaps = []
    for dom, sc in [("vision", "cross_24"), ("llm", "cross_16")]:
        M = selection_summary[dom]["summary"][sc]["methods"]
        B = brier_ref[dom]["summary"][sc]["methods"]["BR_mix"]["means"]
        gaps += [abs(M[k]["cal_nll"] - M["ts_nll"]["cal_nll"]) for k in ("S_insample_ts", "S_berta")]
        gaps.append(abs(B["cal_nll"] - M["ts_brier"]["cal_nll"]))
    num("BertaHeldoutGap", f"{1000 * max(gaps):.1f}")
    m24 = vision_design["vision_3seed_2x2"]["cross_24"]["means"]
    num("TrimOne", f"{m24['ts_nll_trim1pct']['test_err_pp']:.2f}")
    num("TrimTwo", f"{m24['ts_nll_trim2pct']['test_err_pp']:.2f}")
    num("CapFive", f"{m24['ts_nll_cap5']['test_err_pp']:.2f}")
    num("CalLLFull", f"{V['ts_nll']['err']:.2f}")
    num("CalBrierFull", f"{V['ts_brier']['err']:.2f}")

    # within-run stopping: same epoch / later / earlier
    for dom, sc, tag in [("vision", "within_traj", "Vision"), ("llm", "within_trajectory", "Language")]:
        later = same = earlier = 0
        for p in selection_summary[dom]["panels"]:
            c = p["comparison"][sc]
            tn = dict(map(tuple, c["ts_nll"]["picks"]))
            tb = dict(map(tuple, c["ts_brier"]["picks"]))
            for k in tn:
                later += tb[k] > tn[k]
                same += tb[k] == tn[k]
                earlier += tb[k] < tn[k]
        num(f"Runs{tag}", f"{later + same + earlier}")
        num(f"SameStop{tag}", f"{same}")
        num(f"LaterStop{tag}", f"{later}")
        num(f"EarlierStop{tag}", f"{earlier}")

    # =======================================================================
    # Appendix D: per task
    # =======================================================================
    def task_means(dom, sc):
        by = defaultdict(lambda: defaultdict(list))
        for p in selection_summary[dom]["panels"]:
            c = p["comparison"][sc]
            for m in ("raw_nll", "ts_nll", "S_berta", "ts_brier"):
                by[p["task"]][m + "_e"].append(c[m]["means"]["err"])
                by[p["task"]][m + "_n"].append(c[m]["means"]["cal_nll"])
        for p in brier_ref[dom]["panels"]:
            by[p["task"]]["BR_e"].append(p["scopes"][sc]["BR_mix"]["means"]["err"])
        return by

    prow = [r"\multicolumn{8}{@{}l}{\emph{Vision: six backbones and four recipes}} \\"]
    bv = task_means("vision", "cross_24")
    for tk in sorted(PRETTY_V, key=lambda k: PRETTY_V[k]):
        d = {k: fmean(v) for k, v in bv[tk].items()}
        prow.append(
            f"{PRETTY_V[tk]} & {d['raw_nll_e']:.2f} & {d['ts_nll_e']:.2f} & {d['S_berta_e']:.2f} & "
            f"{d['ts_brier_e']:.2f} & {d['BR_e']:.2f} & {sg(d['ts_brier_e'] - d['ts_nll_e'])} & "
            f"{sg(d['ts_brier_n'] - d['ts_nll_n'], 3)} \\\\"
        )
    prow.append(
        rf"\emph{{Mean}} & {V['raw_nll']['err']:.2f} & {V['ts_nll']['err']:.2f} & {V['S_berta']['err']:.2f} & "
        rf"{V['ts_brier']['err']:.2f} & {VB['err']:.2f} & {sg(ve['mean'])} & {sg(vn['mean'], 3)} \\"
    )
    prow += [r"\midrule", r"\multicolumn{8}{@{}l}{\emph{Language: four models and four LoRA configurations}} \\"]
    bl = task_means("llm", "cross_16")
    for tk in sorted(PRETTY_L, key=lambda k: PRETTY_L[k]):
        d = {k: fmean(v) for k, v in bl[tk].items()}
        prow.append(
            f"{PRETTY_L[tk]} & {d['raw_nll_e']:.2f} & {d['ts_nll_e']:.2f} & {d['S_berta_e']:.2f} & "
            f"{d['ts_brier_e']:.2f} & {d['BR_e']:.2f} & {sg(d['ts_brier_e'] - d['ts_nll_e'])} & "
            f"{sg(d['ts_brier_n'] - d['ts_nll_n'], 3)} \\\\"
        )
    prow.append(
        rf"\emph{{Mean}} & {L['raw_nll']['err']:.2f} & {L['ts_nll']['err']:.2f} & {L['S_berta']['err']:.2f} & "
        rf"{L['ts_brier']['err']:.2f} & {LB['err']:.2f} & {sg(-le['mean'])} & {sg(-ln['mean'], 3)} \\"
    )
    write("tab_app_per_task.tex", rf"""
\begin{{tabular}}{{@{{}}lccccc@{{\hskip 14pt}}cc@{{}}}}
\toprule
& Raw & Calibrated & Berta's & Calibrated & Berta's & \multicolumn{{2}}{{c}}{{Cal.\ Brier $-$ cal.\ log-loss}} \\
\cmidrule(l){{7-8}}
Task & log-loss & log-loss & Mix NLL & Brier & Brier-Ref. & error & log-loss \\
\midrule
{chr(10).join(prow)}
\bottomrule
\end{{tabular}}
""")
    ex = [t for t in PRETTY_V if t != "sun397"]
    vt = selection_summary["vision"]["summary"]["cross_24"]["contrasts"]
    num("NoSunDelta", f"{fmean(vt['ts_brier - S_mix2f']['err']['task_means'][t] for t in ex):.2f}")
    per_task_d = [fmean(bv[t]["ts_brier_e"]) - fmean(bv[t]["ts_nll_e"]) for t in PRETTY_V]
    num("TasksBetter", f"{sum(x < -0.005 for x in per_task_d)}")
    num("TasksTied", f"{sum(abs(x) <= 0.005 for x in per_task_d)}")
    num("TasksWorse", f"{sum(x > 0.005 for x in per_task_d)}")

    # =======================================================================
    # Appendix D: composition and diversity
    # =======================================================================
    hh = vision_design["vision_3seed_homo_vs_hetero"]
    composition = prov["matched_pool_composition"]
    sc_b = vision_design["vision_3seed_backbone_scaling"]

    def comp_row(lab, m, n, c=None):
        dn = n["ts_brier_nllfit"] - n["ts_nll"]
        dd = m["ts_brier_nllfit"] - m["ts_nll"]
        cc = f"{sg(c['mean'])} {ci(*c['ci95'])}" if c else sg(dd)
        return (f"{lab} & {m['raw_nll']:.2f} & {m['ts_nll']:.2f} & {m['raw_brier']:.2f} & "
                f"{m['ts_brier_nllfit']:.2f} & {cc} & {sg(dn, 3)} \\\\")

    crow = [r"\multicolumn{7}{@{}l}{\emph{Vision, by composition}} \\"]
    for k, lab in [("within_1", "One run"), ("homo_4_same_backbone", "One backbone, four recipes"),
                   ("hetero_4_same_recipe", "Four backbones, one recipe"),
                   ("hetero_4_mixed_recipe", "Four backbones, mixed recipes"),
                   ("full_24", "Six backbones, four recipes")]:
        c = composition.get(k)
        if c is None:
            t = hh[k]["ts_brier_minus_ts_nll_err"]
            c = {"mean": t["mean"], "ci95": [t["lo95"], t["hi95"]]}
        crow.append(comp_row(lab, hh[k]["means_err_pp"], hh[k]["means_cal_nll"], c))
    crow += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Vision, by number of backbones with four recipes each}} \\"]
    for kb in (1, 2, 3, 4, 6):
        d = sc_b[f"{kb}_backbones_{4 * kb}_cands"]
        crow.append(comp_row(f"{kb} backbone{'s' if kb > 1 else ''}", d["means_err_pp"], d["means_cal_nll"]))
    crow += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Language, by composition}} \\"]
    for k, lab in [("within_trajectory", "One run"), ("within_backbone_4", "One model, four configurations"),
                   ("heterogeneous_4_same_recipe", "Four models, one configuration"),
                   ("cross_16", "Four models, four configurations")]:
        e = lms["summary"][k]["test_error_pp"]
        n_ = lms["summary"][k]["cal_NLL"]["means"]
        m = e["means"]
        c = e["contrasts"]["xfit_TS_NLL minus TS_Brier_NLLfit"]
        crow.append(
            f"{lab} & {m['raw_NLL']:.2f} & {m['xfit_TS_NLL']:.2f} & {m['brier']:.2f} & {m['TS_Brier_NLLfit']:.2f} & "
            f"{sg(-c['mean'])} {ci(-c['hi95'], -c['lo95'])} & {sg(n_['TS_Brier_NLLfit'] - n_['xfit_TS_NLL'], 3)} \\\\"
        )
    write("tab_app_composition.tex", rf"""
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
& Raw & Calibrated & Raw & Calibrated & \multicolumn{{2}}{{c}}{{Cal.\ Brier $-$ cal.\ log-loss}} \\
\cmidrule(l){{6-7}}
Candidate pool & log-loss & log-loss & Brier & Brier & error & log-loss \\
\midrule
{chr(10).join(crow)}
\bottomrule
\end{{tabular}}
""")

    # =======================================================================
    # Appendix D: diverging pools and transfer
    # =======================================================================
    drow = []
    for dom, lab in [("vision", "Vision"), ("llm", "Language")]:
        div = [p for p in tail_summary[dom]["panels"] if not p["same_state"]]
        trade = sum(p["ts_brier_metrics"]["val_err_pp"] < p["ts_nll_metrics"]["val_err_pp"]
                    and p["ts_brier_metrics"]["wrong_oof_nll"] > p["ts_nll_metrics"]["wrong_oof_nll"] for p in div)
        n_all = len(tail_summary[dom]["panels"])
        pmn = transfers[dom]["pair_mean"]
        drow.append(
            f"{lab} & {len(div)}/{n_all} & {trade}/{len(div)} & "
            f"{sg(pmn['validation_nll_gap'] * 1000, 1)} & {sg(pmn['test_nll_gap'] * 1000, 1)} & "
            f"{sg(pmn['validation_brier_gap'] * 1000, 1)} & {sg(pmn['test_brier_gap'] * 1000, 1)} & "
            f"{sg(pmn['test_error_pp_gap'])} \\\\"
        )
        num(f"Diverge{'Vision' if dom == 'vision' else 'Language'}", f"{len(div)}")
        num(f"Trade{'Vision' if dom == 'vision' else 'Language'}", f"{trade}")
        ff = tail_summary[dom]["summary"]
        num(f"FlipTwo{'Vision' if dom == 'vision' else 'Language'}",
            f"{ff['different_config']['flip_2'] + ff['same_config_other_epoch']['flip_2']}")
    write("tab_app_divergence.tex", rf"""
\begin{{tabular}}{{@{{}}lccccccc@{{}}}}
\toprule
& Pools that & Fewer errors, & \multicolumn{{2}}{{c}}{{Log-loss}} & \multicolumn{{2}}{{c}}{{Brier score}} & Test \\
\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}
& disagree & each costlier & validation & test & validation & test & error \\
\midrule
{chr(10).join(drow)}
\bottomrule

\end{{tabular}}
""")

    # =======================================================================
    # Appendix D: time versus configuration
    # =======================================================================
    fr = led["final_return_decomposition"]
    trow = []
    for k, lab in [("raw_nll", "Raw log-loss"), ("ts_nll", "Calibrated log-loss"),
                   ("error", "Validation error"), ("brier", "Raw Brier")]:
        d = fr[k]
        trow.append(f"{lab} & {d['test_error']:.2f} & {sg(d['time'])} & {sg(d['config'])} & "
                    f"{sg(d['total'])} {ci(*d['ci'])} \\\\")
    write("tab_app_time_config.tex", rf"""
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
& Test & \multicolumn{{3}}{{c}}{{Excess over the final checkpoint chosen by the same score}} \\
\cmidrule(l){{3-5}}
Score & error & when to stop & which candidate & total \\
\midrule
{chr(10).join(trow)}
\bottomrule
\end{{tabular}}
""")
    lv = led["small_validation_comparison"][0]
    num("LowValLatest", f"{-lv['latest_minus_earliest'][0]:.2f}")

    # =======================================================================
    # Appendix C: confidence scale
    # =======================================================================
    def cifar_pen(tables, n_tr, contract=None):
        sub = [r for r in tables if r["task"] == "cifar100" and int(r["n_train"]) == n_tr
               and (contract is None or r.get("contract") == contract)]
        by = defaultdict(list)
        for r in sub:
            by[r["policy"]].append(float(r["means"]["test_error_pp"]))
        cap = fmean(by["cap"])
        return {k: fmean(by[k]) - cap for k in ("raw_NLL", "xfit_TS_NLL", "Brier", "error_then_latest", "scale_frozen_ep1")}

    ci_ = led["cifar_regimes"]
    arms = [("repeat_2k", cifar_pen(reg["training_scale_tables"], 2000)),
            ("fresh", cifar_pen(reg["matched_update_tables"], 45000, "matched_schedule")),
            ("repeat_45k", cifar_pen(reg["training_scale_tables"], 45000))]
    crow = []
    for key, pen in arms:
        m = ci_[key]
        crow.append(
            f"{m['examples']} & {m['passes']} & {m['updates']:,} & {m['early']} & "
            f"{m['beta_final'][0]:.2f}--{m['beta_final'][1]:.2f} & {sg(pen['raw_NLL'])} & {sg(pen['xfit_TS_NLL'])} & "
            f"{sg(pen['Brier'])} & {sg(pen['error_then_latest'])} \\\\"
        )
    num("CifarRepeat", f"{arms[0][1]['raw_NLL']:.1f}")
    num("CifarFresh", f"{arms[1][1]['raw_NLL']:.2f}")
    write("tab_app_cifar.tex", rf"""
\begin{{tabular}}{{@{{}}lcccccccc@{{}}}}
\toprule
Training & & & Early raw & Final inverse & \multicolumn{{4}}{{c}}{{Excess test error over the final checkpoint}} \\
\cmidrule(l){{6-9}}
examples & Passes & Updates & stops & temperature $\beta^*$ & raw log-loss & cal.\ log-loss & raw Brier & val.\ error \\
\midrule
{chr(10).join(crow)}
\bottomrule
\end{{tabular}}
""")

    # frozen-norm and frozen-direction monitors (three seeds, ten tasks)
    mech = {(r["monitor"], r["metric"]): r for r in csv.DictReader(open(DATA / "mechanism_monitor_intervals_three_seed.csv"))
            if r["contrast"] == "monitor_minus_raw_nll"}
    sf = mech[("scale_frozen_ep1", "within_candidate_penalty_pp")]
    sff = mech[("scale_frozen_ep1", "final_error_pp")]
    df = mech[("dir_frozen_ep1", "within_candidate_penalty_pp")]
    num("FrozenRun", f"{-float(sf['mean']):.2f}")
    num("FrozenRunCI", f"{-float(sf['hi95']):.2f}, {-float(sf['lo95']):.2f}")
    num("FrozenRunTasks", sf["negative_tasks"])
    num("FrozenPool", f"{-float(sff['mean']):.2f}")
    num("DirFrozenRun", f"{float(df['mean']):.1f}")
    hm1 = vision_design["vision_3seed_homo_vs_hetero"]["within_1"]["means_err_pp"]
    num("RawRunError", f"{hm1['raw_nll']:.2f}")
    num("FrozenRunError", f"{hm1['raw_nll'] + float(sf['mean']):.2f}")
    num("FinalRunError", f"{reg['vision_single_run_final_error_pp']:.2f}")

    # shared-temperature reversals
    cert = loc["certificates_full"]
    rrow = []
    tgt = {"cap": "final checkpoint", "xfit_TS": "calibrated log-loss pick", "later_Lstar_min": "later minimum of $L^*$"}
    for cohort, lab, key in [("vision_summary", "Vision", None), ("llm_summary", "Language", None),
                             ("ls_summary", r"Smoothing suite, $\alpha=0$", "baseline"),
                             ("ls_summary", r"Smoothing suite, $\alpha=0.1$", "ls")]:
        for r in cert[cohort]:
            if key is not None and r["arm"] != key:
                continue
            rrow.append(
                f"{lab} & {tgt[r['target']]} & {r['n']} & {r['flips']} & {100 * r['fraction_all']:.1f} & "
                f"{r['soften']}/{r['sharpen']} & {sg(r['mean_test_error_change_pp'])} \\\\"
            )
    write("tab_app_reversals.tex", rf"""
\begin{{tabular}}{{@{{}}llccccc@{{}}}}
\toprule
& Compared with the raw & & & Reversed & Softening/ & Test error \\
Runs & log-loss stopping point & Runs & Reversed & (\%) & sharpening & change \\
\midrule
{chr(10).join(rrow)}
\bottomrule
\end{{tabular}}
""")
    vs = [r for r in cert["vision_summary"] if r["target"] == "cap"][0]
    lsum = [r for r in cert["llm_summary"] if r["target"] == "cap"][0]
    lss = [r for r in cert["ls_summary"] if r["target"] == "cap" and r["arm"] == "ls"][0]
    num("RevVision", f"{vs['flips']} of {vs['n']}")
    num("RevLanguage", f"{lsum['flips']} of {lsum['n']}")
    num("RevLS", f"{lss['flips']}/{lss['n']}")

    # label smoothing and weight decay
    ls_tab = loc["ls_full_methods_table"]
    ls_by = {(r["task"], r["arm"], r["target"]): r for r in loc["certificates_full"]["ls_by_task"]}
    lrow = []
    for tk, lab in [("cifar100", "CIFAR-100"), ("dtd", "DTD"), ("dermamnist", "DermaMNIST"), ("sun397", "SUN397")]:
        m = ls_tab[tk]
        c = ls_by[(tk, "ls", "cap")]
        lrow.append(
            f"{lab} & {sg(m['raw_nll']['ce_own_cap_pp'])} & {sg(m['raw_nll']['ls_own_cap_pp'])} & "
            f"{sg(m['xfit_ts_nll']['ls_own_cap_pp'])} & {sg(m['brier']['ls_own_cap_pp'])} & "
            f"{sg(m['error_then_latest']['ls_own_cap_pp'])} & {c['sharpen']}/{c['n']} \\\\"
        )
    wd = led["weight_decay_sweep"]
    wrow = [f"{lab} & " + " & ".join(sg(v) for v in vals) + r" \\" for lab, vals in wd["rows"]]
    write("tab_app_ls_wd.tex", rf"""
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
& Cross-entropy & \multicolumn{{4}}{{c}}{{Label smoothing $0.1$}} & Sharpening \\
\cmidrule(lr){{3-6}}
Task & raw log-loss & raw log-loss & cal.\ log-loss & raw Brier & val.\ error & reversals \\
\midrule
{chr(10).join(lrow)}
\bottomrule
\end{{tabular}}\par\vskip 0.1in
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
& \multicolumn{{4}}{{c}}{{Weight decay}} \\
\cmidrule(l){{2-5}}
Task and recipe & $0$ & default & $0.1$ & $0.3$ \\
\midrule
{chr(10).join(wrow)}
\bottomrule
\end{{tabular}}
""")

    # =======================================================================
    tb = paired_returns["ts_brier_minus_ts_nll"]
    num("BrierVsLLRaw", f"{-tb['raw_archive']['mean']:.2f}")
    num("BrierVsLLErr", f"{-tb['error_archive']['mean']:.2f}")
    # validation error versus the calibrated Brier score on the raw log-loss archives (Section 5)
    common_returns = J("common_returns.json")
    pick = defaultdict(dict)
    for r in common_returns["rows"]:
        pick[(r["task"], r["proposer"], r["seed"], r["backbone"])][r["selector"]] = (r["raw_pick"], r["raw_error_pp"])
    assert len(pick) == 42
    differ = [cb[1] - ve[1] for ve, cb in ((v["error_latest"], v["ts_brier"]) for v in pick.values()) if ve[0] != cb[0]]
    num("VEBrierSame", f"{len(pick) - len(differ)}")
    num("VEBrierDiffer", f"{len(differ)}")
    num("VEBrierBetter", f"{sum(x < 0 for x in differ)}")

    # =======================================================================
    # Appendix E: retention
    # =======================================================================
    RULES = [("raw_NLL", "raw LL"), ("xfit_TS_NLL", "cal.\\ LL"), ("error_pp", "val.\\ err."),
             ("brier", "raw Brier"), ("xfit_TS_Brier_same_beta", "cal.\\ Brier")]
    # the replay pruned by each online score (all four histories in the replay archive)
    agg = defaultdict(list)
    for r in crossed_returns["vision"]:
        agg[(r["history"], r["scope"], r["return_rule"])].append(r["test_error_pp"])
    vrow = []
    for hist, hlab in [("raw_NLL", "raw LL"), ("xfit_TS_NLL", "cal.\\ LL"), ("error_pp", "val.\\ err."),
                       ("brier", "raw Brier")]:
        for scope, lab in [("survivor_cap", f"Pruned by {hlab}, final rung"), ("all_reported", r"\quad all rungs")]:
            vrow.append(lab + " & " + " & ".join(f"{fmean(agg[(hist, scope, k)]):.2f}" for k, _ in RULES) + r" \\")
    q4 = {}
    for r in csv.DictReader(open(DATA / "one_shot_reference.csv")):
        q4[(int(r["t"]), int(r["k"]), r["monitor"], r["scope"], r["rule"])] = r
    # the calibrated Brier column is recomputed on CPU from the exported state table by
    # The one-shot replay first reproduces the 16 archived reference cells exactly.
    one_shot_returns = json.load(open(DATA / "one_shot_returns.json"))["cells"]
    qrow = []
    for t_, k_, lab in [(2, 8, "Epoch 2, keep 8"), (5, 8, "Epoch 5, keep 8"),
                        (8, 1, "Epoch 8, keep 1"), (12, 2, "Epoch 12, keep 2")]:
        g = {rule: float(q4[(t_, k_, "raw_nll", "S_reach", rule)]["gain"]) for rule in
             ("raw_nll", "ts_nll", "error_latest", "brier")}
        av = float(q4[(t_, k_, "raw_nll", "S_reach", "error_latest")]["avail"])
        c = one_shot_returns[f"{t_}_{k_}"]
        assert abs(c["raw_nll"] - g["raw_nll"]) < 1e-9 and abs(c["avail"] - av) < 1e-9
        qrow.append(f"{lab} & {sg(g['raw_nll'])} & {sg(g['ts_nll'])} & {sg(g['error_latest'])} & "
                    f"{sg(g['brier'])} & {sg(c['ts_brier'])} & {sg(av)} \\\\")
    lagg = defaultdict(list)
    for r in crossed_returns["llm"]:
        if r["history"] == "raw_NLL":
            lagg[(r["library"], r["scope"], r["return_rule"])].append(r["test_error_pp"])
    lrow = []
    for lib in ("Optuna", "Ray_Tune", "Syne_Tune", "SMAC3", "HpBandSter"):
        for scope, lab in [("survivor_cap", lib.replace("_", " ") + ", final rung"), ("all_reported", r"\quad all rungs")]:
            lrow.append(lab + " & " + " & ".join(f"{fmean(lagg[(lib, scope, k)]):.2f}" for k, _ in RULES) + r" \\")
    hdr = " & ".join(h for _, h in RULES)
    write("tab_app_retention.tex", rf"""
\begin{{tabular*}}{{0.68\textwidth}}{{@{{\extracolsep{{\fill}}}}lccccc@{{}}}}
\toprule
Vision, Successive Halving & {hdr} \\
\midrule
{chr(10).join(vrow[:2])}
\addlinespace[2pt]
{chr(10).join(vrow[2:4])}
\addlinespace[2pt]
{chr(10).join(vrow[4:6])}
\addlinespace[2pt]
{chr(10).join(vrow[6:])}
\midrule
Language, native HPO libraries & {hdr} \\
\midrule
{chr(10).join(lrow)}
\bottomrule
\end{{tabular*}}\par\vskip 0.1in
\begin{{tabular*}}{{0.68\textwidth}}{{@{{\extracolsep{{\fill}}}}lcccccc@{{}}}}
\toprule
One-shot pruning & raw LL & cal.\ LL & val.\ err. & raw Brier & cal.\ Brier & best \\
\midrule
{chr(10).join(qrow)}
\bottomrule
\end{{tabular*}}
""")

    # =======================================================================
    # numbers quoted in appendix prose
    # =======================================================================
    lr = led["learning_rate_shift"]
    num("SMACShift", f"{lr['smac_err'] / lr['smac_raw']:.1f}")
    num("TPEShift", f"{lr['tpe_err'] / lr['tpe_raw']:.1f}")
    lines = ["% generated by scripts/make_tables.py"]
    for k, v in NUMBERS.items():
        lines.append(rf"\newcommand{{\n{k}}}{{{v}}}")
    (TABS / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"tables written to {TABS}; {len(NUMBERS)} prose numbers")


if __name__ == "__main__":
    main()
