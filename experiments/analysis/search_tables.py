#!/usr/bin/env python3
"""Main-text and supplementary tables and numbers from the frozen sequential-search and validation-size archives.

Intervals come from the official aggregation code:
  vision searches  -> search_stats.comparison  (18 clusters, rng 20261204, 10,000 draws)
  language searches -> search_stats.paired_stats      (6 model x task clusters, Random(0), 4,000 draws)
  fixed pools       -> validation_size.json task bootstrap (10,000 draws)
"""
from collections import defaultdict
import json
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
from search_stats import LM_MONITORS, comparison, identity, lm_error, paired_stats

parser = ArgumentParser(description=__doc__)
parser.add_argument("--search-summaries", type=Path, required=True)
parser.add_argument("--pool-analyses", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
ROOT, EXP, POOL_ANALYSES = args.output, args.search_summaries, args.pool_analyses
TAB = ROOT / "tables"
TAB.mkdir(parents=True, exist_ok=True)
MINUS = "−"


# ---------------------------------------------------------------- formatting
def f2(x):
    s = f"{x:.2f}"
    return s.replace("-", "$-$") if x < 0 else s


def sgn(x):
    s = f"{abs(x):.2f}"
    return ("$-$" if x < 0 else "$+$") + s if round(x, 2) != 0 else "0.00"


def ci(lo, hi):
    return f"[{sgn(lo)}, {sgn(hi)}]"


# ---------------------------------------------------------------- vision
V = json.loads((EXP / "vision_searches.json").read_text())
paired = defaultdict(dict)
for h in V["histories"]:
    key = identity(h["cell"])
    paired[key[:-1]][key[-1]] = h
assert len(paired) == 54 and all(len(b) == 5 for b in paired.values())


def vr(b, m, rule, scope="all_evaluated"):
    return b[m]["archive"][scope]["returns"][rule]["test_error_pp"]


def vcmp(left, right):
    c = comparison(paired, left, right)
    d = [p["left_minus_right_pp"] for p in c["pairs"]]
    return dict(mean=c["mean_pp"], lo=c["interval_pp"][0], hi=c["interval_pp"][1],
                better=sum(x < -1e-9 for x in d), tie=sum(abs(x) <= 1e-9 for x in d),
                worse=sum(x > 1e-9 for x in d), d=d)


def vmean(f):
    return float(np.mean([f(b) for b in paired.values()]))


# sanity: reproduce the stored official comparison
chk = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "cal_Brier", "native"))
stored = V["comparisons"]["raw_NLL_archive_cal_Brier_vs_online_cal_Brier"]
assert abs(chk["mean"] - stored["mean_pp"]) < 1e-12 and np.allclose([chk["lo"], chk["hi"]], stored["interval_pp"])

# ---------------------------------------------------------------- language
L = json.loads((EXP / "language_searches.json").read_text())
blocks = defaultdict(dict)
for r in L["results"]:
    blocks[(r["seed"], r["model"], r["task"])][r["monitor"]] = r
assert len(blocks) == 18 and all(set(b) == set(LM_MONITORS) for b in blocks.values())


def le(b, m, rule, scope="all_evaluated"):
    return lm_error(b[m], rule, scope)


def lcmp(f):
    s = paired_stats(blocks, f)
    d = [f(b) for b in blocks.values()]
    return dict(mean=s["mean_pp"], lo=s["ci95_pp"][0], hi=s["ci95_pp"][1],
                better=sum(x < -1e-9 for x in d), tie=sum(abs(x) <= 1e-9 for x in d),
                worse=sum(x > 1e-9 for x in d), d=d)


def lmean(f):
    return float(np.mean([f(b) for b in blocks.values()]))


# sanity: reproduce the stored language-search contrast for raw_nll all-evaluated re-selection vs native
s = lcmp(lambda b: le(b, "raw_nll", "raw_nll") - le(b, "raw_nll", "native"))
stored_lm = L["archive_reselection"]["within_raw_nll"]["all_evaluated"]["raw_nll"]
assert abs(s["mean"] - stored_lm["mean_pp"]) < 1e-12
assert np.allclose([s["lo"], s["hi"]], stored_lm["ci95_pp"], rtol=0, atol=1e-12)

# ---------------------------------------------------------------- Table 1, panel A
rows_a = [
    ("Native library return", ("native", "all_evaluated"), ("native", "all_evaluated")),
    ("Final rung, validation error", ("val_error", "final_only"), ("val_err_pp", "cap_only")),
    ("All rungs, raw log-loss", ("raw_NLL", "all_evaluated"), ("raw_nll", "all_evaluated")),
    ("All rungs, raw Brier", ("raw_Brier", "all_evaluated"), ("raw_brier", "all_evaluated")),
    ("All rungs, calibrated log-loss", ("cal_NLL", "all_evaluated"), ("cal_nll", "all_evaluated")),
    ("All rungs, validation error", ("val_error", "all_evaluated"), ("val_err_pp", "all_evaluated")),
    ("All rungs, calibrated Brier", ("cal_Brier", "all_evaluated"), ("cal_brier", "all_evaluated")),
]
NUM = {}
lines_a = []
for label, (vrule, vscope), (lrule, lscope) in rows_a:
    ve = vmean(lambda b: vr(b, "raw_NLL", vrule, vscope))
    lerr = lmean(lambda b: le(b, "raw_nll", lrule, lscope))
    if vrule == "native":
        cells = [f"{ve:.2f}", "--", f"{lerr:.2f}", "--"]
    else:
        vc = vcmp(lambda b: vr(b, "raw_NLL", vrule, vscope), lambda b: vr(b, "raw_NLL", "native"))
        lc = lcmp(lambda b: le(b, "raw_nll", lrule, lscope) - le(b, "raw_nll", "native"))
        cells = [f"{ve:.2f}", f"{sgn(vc['mean'])} {ci(vc['lo'], vc['hi'])}",
                 f"{lerr:.2f}", f"{sgn(lc['mean'])} {ci(lc['lo'], lc['hi'])}"]
        NUM[f"A:{vrule}:{vscope}"] = vc
        NUM[f"A:{lrule}:{lscope}"] = lc
    if "calibrated Brier" in label:
        cells = [rf"\textbf{{{c}}}" if c != "--" else c for c in cells]
    lines_a.append(f"{label} & " + " & ".join(cells) + r" \\")

# ---------------------------------------------------------------- Table 1, panel B
rows_b = [("Raw log-loss", "raw_NLL", "raw_nll"), ("Raw Brier", "raw_Brier", None),
          ("Calibrated log-loss", "cal_NLL", "cal_nll"), ("Validation error", "val_error", "val_error"),
          ("Calibrated Brier", "cal_Brier", "cal_brier")]
lines_b = []
for label, vm, lm in rows_b:
    vn = vmean(lambda b: vr(b, vm, "native"))
    vc = vmean(lambda b: vr(b, vm, "cal_Brier"))
    if lm is None:
        ln_s, lc_s = "--", "--"
    else:
        ln_s = f"{lmean(lambda b: le(b, lm, 'native')):.2f}"
        lc_s = f"{lmean(lambda b: le(b, lm, 'cal_brier')):.2f}"
    cells = [f"{vn:.2f}", f"{vc:.2f}", ln_s, lc_s]
    lines_b.append(f"{label} & " + " & ".join(cells) + r" \\")

tab1 = "\n".join([
    r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccc@{}}",
    r"\toprule",
    r"& \multicolumn{2}{c}{Vision, 54 searches} & \multicolumn{2}{c}{Language, 18 searches} \\",
    r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
    r"\textbf{(A)} Return from raw log-loss searches & Error & Change [95\% CI] & Error & Change [95\% CI] \\",
    r"\midrule",
    *lines_a,
    r"\midrule",
    r"\textbf{(B)} Online monitor of the search & Native & Common rule & Native & Common rule \\",
    r"\midrule",
    *lines_b,
    r"\bottomrule",
    r"\end{tabular*}",
])
(TAB / "tab1_realsearch.tex").write_text(tab1 + "\n")

# ---------------------------------------------------------------- headline contrasts for the text
K = {}
K["v_native_gap"] = vcmp(lambda b: vr(b, "raw_NLL", "native"), lambda b: vr(b, "cal_Brier", "native"))
K["v_common_gap"] = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "cal_Brier", "cal_Brier"))
K["v_common_gap_ve_arch"] = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "val_error", "cal_Brier"))
K["v_resel_vs_fresh"] = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "cal_Brier", "native"))
K["v_calB_vs_finalVE"] = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "raw_NLL", "val_error", "final_only"))
K["v_calB_vs_rawB"] = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "raw_NLL", "raw_Brier"))
K["v_calB_vs_allVE"] = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "raw_NLL", "val_error"))
for r in ["raw_NLL", "raw_Brier", "cal_NLL", "val_error", "cal_Brier"]:
    K[f"v_arch_rule_{r}"] = vcmp(lambda b, r=r: vr(b, "raw_NLL", r), lambda b, r=r: vr(b, "cal_Brier", r))
    K[f"v_arch_rule_{r}_vsVE"] = vcmp(lambda b, r=r: vr(b, "raw_NLL", r), lambda b, r=r: vr(b, "val_error", r))
K["l_native_gap"] = lcmp(lambda b: le(b, "raw_nll", "native") - le(b, "cal_brier", "native"))
K["l_common_gap"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "cal_brier", "cal_brier"))
K["l_resel_vs_fresh"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "cal_brier", "native"))
K["l_calB_vs_capVE"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "raw_nll", "val_err_pp", "cap_only"))
K["l_calB_vs_allVE"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "raw_nll", "val_err_pp"))
K["l_calB_vs_capVE_cap"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier", "cap_only") - le(b, "raw_nll", "val_err_pp", "cap_only"))
K["l_calB_vs_rawnll_all"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "raw_nll", "raw_nll"))
K["l_calB_vs_rawB_all"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "raw_nll", "raw_brier"))
K["l_calB_cap_vs_native"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier", "cap_only") - le(b, "raw_nll", "native"))

# budgets selected (language)
nat_budget = defaultdict(int)
raw_all_budget = defaultdict(int)
for b in blocks.values():
    nat_budget[b["raw_nll"]["native"]["budget"]] += 1
    for m in LM_MONITORS:
        raw_all_budget[b[m]["all_evaluated"]["picks"]["raw_nll"]["budget"]] += 1
K["l_native_budget_rawnll"] = dict(nat_budget)
K["l_rawnll_all_budget_all_archives"] = dict(raw_all_budget)
K["within_half_pp"] = dict(common=sum(abs(x) <= 0.5 for x in K["v_common_gap"]["d"]),
                           native=sum(abs(x) <= 0.5 for x in K["v_native_gap"]["d"]))


# calibrated Brier versus calibrated log-loss inside the raw log-loss archives
K["v_calB_vs_calNLL_all"] = vcmp(lambda b: vr(b, "raw_NLL", "cal_Brier"), lambda b: vr(b, "raw_NLL", "cal_NLL"))
K["l_calB_vs_calNLL_all"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "raw_nll", "cal_nll"))
K["l_rawnll_all_vs_native"] = lcmp(lambda b: le(b, "raw_nll", "raw_nll") - le(b, "raw_nll", "native"))
K["l_calB_all_vs_cap"] = lcmp(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "raw_nll", "cal_brier", "cap_only"))
K["l_VE_all_vs_cap"] = lcmp(lambda b: le(b, "raw_nll", "val_err_pp") - le(b, "raw_nll", "val_err_pp", "cap_only"))
K["v_resel_vs_fresh_counts"] = {k: K["v_resel_vs_fresh"][k] for k in ("better", "tie", "worse")}


def vepoch(h, rule):
    return h["archive"]["all_evaluated"]["returns"][rule]["epoch"]


ep = {}
for rule in ["raw_NLL", "val_error", "cal_Brier"]:
    es = [vepoch(b["raw_NLL"], rule) for b in paired.values()]
    ep[rule] = dict(le5=sum(e <= 5 for e in es), mid=sum(5 < e < 20 for e in es), e20=sum(e == 20 for e in es))
ep["raw_NLL_all270_le5"] = sum(vepoch(h, "raw_NLL") <= 5 for h in V["histories"])
K["v_epochs_in_rawLL_archives"] = ep
K["v_rungs_per_history"] = dict(mean=float(np.mean([int(h["archive"]["all_evaluated"]["n"]) for h in V["histories"]])),
                                total=int(sum(int(h["archive"]["all_evaluated"]["n"]) for h in V["histories"])))
K["v_epochs_per_history"] = dict(min=float(min(float(h["epochs"]) for h in V["histories"])),
                                 max=float(max(float(h["epochs"]) for h in V["histories"])))

lb = {}
for m in LM_MONITORS:
    lb["native_" + m] = dict(sorted(defaultdict(int, {}).items()))
    c = defaultdict(int)
    for b in blocks.values():
        c[int(b[m]["native"]["budget"])] += 1
    lb["native_" + m] = dict(sorted(c.items()))
for rule in ["raw_nll", "val_err_pp", "cal_brier", "cal_nll"]:
    c = defaultdict(int)
    for b in blocks.values():
        c[int(b["raw_nll"]["all_evaluated"]["picks"][rule]["budget"])] += 1
    lb["picks_rawLL_" + rule] = dict(sorted(c.items()))
K["l_budgets"] = lb

# Figure 2(d): all rungs minus final rung, mean over tasks of per-task means
f2d = {}
for rk in ["raw_NLL", "cal_NLL", "val_error", "cal_Brier"]:
    per_t = [np.mean([vr(b, "raw_NLL", rk) - vr(b, "raw_NLL", rk, "final_only") for k, b in paired.items() if k[0] == t])
             for t in sorted({k[0] for k in paired})]
    f2d["v_" + rk] = float(np.mean(per_t))
for rk in ["raw_nll", "cal_nll", "val_err_pp", "cal_brier"]:
    per_t = [np.mean([le(b, "raw_nll", rk) - le(b, "raw_nll", rk, "cap_only") for k, b in blocks.items() if k[2] == t])
             for t in sorted({k[2] for k in blocks})]
    f2d["l_" + rk] = float(np.mean(per_t))
K["fig2d_all_minus_final"] = f2d

# Figure 2(d): all rungs minus final rung, mean over tasks of per-task means
f2d = {}
for rk in ["raw_NLL", "cal_NLL", "val_error", "cal_Brier"]:
    per_t = [np.mean([vr(b, "raw_NLL", rk) - vr(b, "raw_NLL", rk, "final_only") for k, b in paired.items() if k[0] == t])
             for t in ("dermamnist", "dtd", "eurosat")]
    f2d["v_" + rk] = float(np.mean(per_t))
for rk in ["raw_nll", "cal_nll", "val_err_pp", "cal_brier"]:
    per_t = [np.mean([le(b, "raw_nll", rk) - le(b, "raw_nll", rk, "cap_only") for k, b in blocks.items() if k[2] == t])
             for t in ("arc_challenge", "openbookqa", "medqa")]
    f2d["l_" + rk] = float(np.mean(per_t))
K["fig2d_all_minus_final"] = f2d

# Figure 2(b) markers: median ratio of returned learning rates, raw log-loss over validation-error search
sel = {}
for pr in sorted({k[3] for k in paired}):
    rs = [vr_lr / ve_lr for k, b in paired.items() if k[3] == pr
          for vr_lr, ve_lr in [(float(b["raw_NLL"]["archive"]["all_evaluated"]["returns"]["native"]["lr"]),
                                float(b["val_error"]["archive"]["all_evaluated"]["returns"]["native"]["lr"]))]]
    sel[pr] = float(np.median(rs))
K["v_native_lr_ratio_rawLL_over_VE"] = sel

# archive oracles (appendix): vision split-test and language cross-fit test oracles
orc = {}
for scope in ["all_evaluated", "final_only"]:
    orc["v_split_" + scope + "_rawLL"] = vmean(lambda b: float(b["raw_NLL"]["archive"][scope]["split_test_oracle_pp"]))
    orc["v_split_" + scope + "_calB"] = vmean(lambda b: float(b["cal_Brier"]["archive"][scope]["split_test_oracle_pp"]))
for scope in ["all_evaluated", "cap_only"]:
    orc["l_cross_" + scope + "_rawLL"] = lmean(lambda b: float(b["raw_nll"][scope]["oracle"]["crossfit_oracle_pp"]))
    orc["l_cross_" + scope + "_calB"] = lmean(lambda b: float(b["cal_brier"][scope]["oracle"]["crossfit_oracle_pp"]))
K["oracles"] = orc


# per-task means (appendix)
def per_task_v():
    out = {}
    for t in ["dermamnist", "dtd", "eurosat"]:
        bs = [b for k, b in paired.items() if k[0] == t]
        out[t] = dict(native=np.mean([vr(b, "raw_NLL", "native") for b in bs]),
                      resel=np.mean([vr(b, "raw_NLL", "cal_Brier") for b in bs]),
                      fresh=np.mean([vr(b, "cal_Brier", "native") for b in bs]), n=len(bs))
    return out


def per_task_l():
    out = {}
    for t in ["arc_challenge", "openbookqa", "medqa"]:
        bs = [b for k, b in blocks.items() if k[2] == t]
        out[t] = dict(native=np.mean([le(b, "raw_nll", "native") for b in bs]),
                      resel=np.mean([le(b, "raw_nll", "cal_brier") for b in bs]),
                      fresh=np.mean([le(b, "cal_brier", "native") for b in bs]), n=len(bs))
    return out


K["per_task_vision"] = per_task_v()
K["per_task_language"] = per_task_l()

# ---------------------------------------------------------------- Table 2 (fixed pools, full validation sets)
rep = (EXP / "validation_size.md").read_text().splitlines()


def validation_row(scope):
    for ln in rep:
        if ln.startswith(f"| {scope} | "):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            vals = cells[7:]
            names = ["raw_NLL", "cal_NLL", "cal_Brier", "raw_Brier", "VE_latest", "VE_earliest", "VE_latest_then_TS", "final_step_VE"]
            return {n: tuple(float(x) for x in v.split(" / ")) for n, v in zip(names, vals)}
    raise KeyError(scope)


def validation_contrast(modality, design, ref):
    for ln in rep:
        if ln.startswith(f"| {modality} | {design} | {ref} |"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            return cells[3], cells[4]
    raise KeyError((modality, design, ref))


cv, cl = validation_row("vision / full_val"), validation_row("language / full_val")
order2 = [("Final, validation error", "final_step_VE"), ("Raw log-loss", "raw_NLL"),
          ("Calibrated log-loss", "cal_NLL"), ("Validation error", "VE_latest"),
          ("Raw Brier", "raw_Brier"), ("Calibrated Brier", "cal_Brier")]
lines2 = []
best = [min(round(cv[k][0], 2) for _, k in order2), min(round(cv[k][1], 1) for _, k in order2),
        min(round(cl[k][0], 2) for _, k in order2), min(round(cl[k][1], 1) for _, k in order2)]
for label, key in order2:
    a, b = cv[key], cl[key]
    vals = [round(a[0], 2), round(a[1], 1), round(b[0], 2), round(b[1], 1)]
    cells = [f"{a[0]:.2f}", f"{a[1]:.1f}", f"{b[0]:.2f}", f"{b[1]:.1f}"]
    cells = [rf"\textbf{{{c}}}" if v == bv else c for c, v, bv in zip(cells, vals, best)]
    lines2.append(f"{label} & " + " & ".join(cells) + r" \\")


def format_validation(s, nd):
    m, rest = s.split(" [")
    lo, hi = rest.rstrip("]").split(", ")
    g = lambda x: (f"{float(x):+.{nd}f}").replace("+", "$+$").replace("-", "$-$")
    return f"{g(m)} [{g(lo)}, {g(hi)}]"


cvn, cvl = validation_contrast("vision", "full_val", "cal_NLL")
cln, cll = validation_contrast("language", "full_val", "cal_NLL")
K["full_validation_calB_minus_calNLL"] = dict(vision_err=cvn, vision_nll=cvl, language_err=cln, language_nll=cll)
for ref in ["VE_latest", "final_step_VE"]:
    for mod in ["vision", "language"]:
        try:
            K[f"full_validation_calB_minus_{ref}_{mod}"] = validation_contrast(mod, "full_val", ref)
        except KeyError:
            pass
tab2 = "\n".join([
    r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lcccc@{}}",
    r"\toprule",
    r"& \multicolumn{2}{c}{Vision, 30 pools} & \multicolumn{2}{c}{Language, 18 pools} \\",
    r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
    r"Return rule & Error & Log-loss & Error & Log-loss \\",
    r"\midrule",
    *lines2,
    r"\bottomrule",
    r"\end{tabular*}",
])
(TAB / "tab2_fixed_pools.tex").write_text(tab2 + "\n")


# ---------------------------------------------------------------- numbers dump (for writing and audit)
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if k != "d"}
    if isinstance(o, (np.floating, float)):
        return round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


(ROOT / "data").mkdir(exist_ok=True)
(ROOT / "data" / "search_metrics.json").write_text(json.dumps(clean({**K, "primary_results": NUM}), indent=1))
print("wrote tables/tab1_realsearch.tex, tables/tab2_fixed_pools.tex, data/search_metrics.json")
for k, v in K.items():
    if isinstance(v, dict) and "lo" in v:
        print(f"{k:28s} {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]  better/tie/worse {v['better']}/{v['tie']}/{v['worse']}")
    else:
        print(k, clean(v))


# ---------------------------------------------------------------- Appendix table: real searches by task, proposer and model
def vrow(label, bs):
    m = lambda f: float(np.mean([f(b) for b in bs]))
    cells = [m(lambda b: vr(b, "raw_NLL", "native")),
             m(lambda b: vr(b, "raw_NLL", "val_error", "final_only")),
             m(lambda b: vr(b, "raw_NLL", "raw_NLL")),
             m(lambda b: vr(b, "raw_NLL", "cal_Brier")),
             m(lambda b: vr(b, "cal_Brier", "native")),
             m(lambda b: float(b["raw_NLL"]["archive"]["all_evaluated"]["split_test_oracle_pp"])),
             m(lambda b: float(b["cal_Brier"]["archive"]["all_evaluated"]["split_test_oracle_pp"]))]
    return f"{label} & {len(bs)} & " + " & ".join(f"{c:.2f}" for c in cells) + r" \\"


def lrow(label, bs):
    m = lambda f: float(np.mean([f(b) for b in bs]))
    cells = [m(lambda b: le(b, "raw_nll", "native")),
             m(lambda b: le(b, "raw_nll", "val_err_pp", "cap_only")),
             m(lambda b: le(b, "raw_nll", "raw_nll")),
             m(lambda b: le(b, "raw_nll", "cal_brier")),
             m(lambda b: le(b, "cal_brier", "native")),
             m(lambda b: float(b["raw_nll"]["all_evaluated"]["oracle"]["crossfit_oracle_pp"])),
             m(lambda b: float(b["cal_brier"]["all_evaluated"]["oracle"]["crossfit_oracle_pp"]))]
    return f"{label} & {len(bs)} & " + " & ".join(f"{c:.2f}" for c in cells) + r" \\"


VT = {"dermamnist": "DermaMNIST", "dtd": "DTD", "eurosat": "EuroSAT"}
VP = {"random_sh": "Random sampling", "smac_rf": "SMAC", "optuna_tpe": "TPE"}
VB = {"dinov3_vit_b": "DINOv3 ViT-B", "siglip2_b": "SigLIP2-B"}
LT = {"arc_challenge": "ARC-Challenge", "openbookqa": "OpenBookQA", "medqa": "MedQA"}
LMOD = {"Qwen/Qwen3-4B": "Qwen3-4B", "microsoft/Phi-4-mini-instruct": "Phi-4-mini-instruct"}
rows = [r"\multicolumn{9}{@{}l}{\emph{Vision, by task, proposer and backbone}} \\"]
rows += [vrow(lab, [b for k, b in paired.items() if k[0] == t]) for t, lab in VT.items()]
rows += [vrow(lab, [b for k, b in paired.items() if k[3] == p]) for p, lab in VP.items()]
rows += [vrow(lab, [b for k, b in paired.items() if k[1] == bb]) for bb, lab in VB.items()]
rows += [vrow(r"\emph{All vision}", list(paired.values())), r"\midrule",
         r"\multicolumn{9}{@{}l}{\emph{Language, by task and model}} \\"]
rows += [lrow(lab, [b for k, b in blocks.items() if k[2] == t]) for t, lab in LT.items()]
rows += [lrow(lab, [b for k, b in blocks.items() if k[1] == mm]) for mm, lab in LMOD.items()]
rows += [lrow(r"\emph{All language}", list(blocks.values()))]
tab_app = "\n".join([
    r"\begin{tabular}{@{}lcccccccc@{}}",
    r"\toprule",
    r"& & \multicolumn{5}{c}{Test error of the returned model (\%)} & \multicolumn{2}{c}{Split-test best (\%)} \\",
    r"\cmidrule(lr){3-7}\cmidrule(l){8-9}",
    r"& & Native & Final rung & All rungs & All rungs & Fresh cal.\ & Raw log-loss & Cal.\ Brier \\",
    r"Stratum & Blocks & return & val.\ error & raw log-loss & cal.\ Brier & Brier search & archive & archive \\",
    r"\midrule",
    *rows,
    r"\bottomrule",
    r"\end{tabular}",
])
(TAB / "tab_app_realsearch.tex").write_text(tab_app + "\n")
print("wrote tables/tab_app_realsearch.tex")


# ================================================================ Supplementary tables and numeric macros
SEARCH_MACROS = {}

# archive bests (best test error in an archive, visible to no validation rule)
o_v = {m: float(np.mean([h["archive"]["all_evaluated"]["empirical_oracle_pp"]
                         for h in V["histories"] if h["cell"]["monitor"] == m])) for m in ("raw_NLL", "cal_Brier")}
o_l = {m: float(np.mean([r["all_evaluated"]["oracle"]["naive_oracle_pp"]
                         for r in L["results"] if r["monitor"] == m])) for m in ("raw_nll", "cal_brier")}
SEARCH_MACROS["OracleRawV"], SEARCH_MACROS["OracleCalBV"] = f"{o_v['raw_NLL']:.2f}", f"{o_v['cal_Brier']:.2f}"
SEARCH_MACROS["OracleRawL"], SEARCH_MACROS["OracleCalBL"] = f"{o_l['raw_nll']:.2f}", f"{o_l['cal_brier']:.2f}"
SEARCH_MACROS["OracleHeadV"] = f"{vmean(lambda b: vr(b, 'raw_NLL', 'cal_Brier')) - o_v['raw_NLL']:.1f}"
SEARCH_MACROS["OracleHeadL"] = f"{lmean(lambda b: le(b, 'raw_nll', 'cal_brier')) - o_l['raw_nll']:.1f}"

# temperature fitted to the Brier score instead of log-loss (full pools)
vision_design = json.loads((POOL_ANALYSES / "vision_pool_design.json").read_text())["vision_3seed_2x2"]["cross_24"]["means"]
lms = json.loads((POOL_ANALYSES / "language_pool_design.json").read_text())["summary"]["cross_16"]["test_error_pp"]["means"]
SEARCH_MACROS["BrFitV"], SEARCH_MACROS["NllFitV"] = f"{vision_design['ts_brier_brfit']['test_err_pp']:.2f}", f"{vision_design['ts_brier_nllfit']['test_err_pp']:.2f}"
SEARCH_MACROS["BrFitL"], SEARCH_MACROS["NllFitL"] = f"{lms['TS_Brier_Brierfit']:.2f}", f"{lms['TS_Brier_NLLfit']:.2f}"

# All rules across scopes, full-pool validation error uses the same ties as Table 2
selection_summary = json.loads((POOL_ANALYSES / "model_selection_summary.json").read_text())
brier_ref = json.loads((POOL_ANALYSES / "brier_refinement.json").read_text())
scopes = [("vision", "within_traj"), ("vision", "within_backbone_4"), ("vision", "cross_24"),
          ("llm", "within_trajectory"), ("llm", "within_backbone_4"), ("llm", "cross_16")]
full_validation = {"vision": cv, "llm": cl}
validation_rule = {"raw_nll": "raw_NLL", "ts_nll": "cal_NLL", "error_latest": "VE_latest", "brier": "raw_Brier", "ts_brier": "cal_Brier"}


# validation error inside one run / one backbone or model, using the same tie rule as the full pool
sve = json.loads((EXP / "scope_validation_error.json").read_text())
assert sve["full_pool_anchors_matched"] == 48
sve = {(r["domain"], r["scope"]): r["latest_error_mean_pct"] for r in sve["summary"]}
sve_key = {("vision", "within_traj"): ("vision", "one_run"), ("vision", "within_backbone_4"): ("vision", "one_family"),
           ("llm", "within_trajectory"): ("language", "one_run"), ("llm", "within_backbone_4"): ("language", "one_family")}


def s5_cell(dom, sc, key):
    if key == "error_latest" and (dom, sc) in sve_key:
        return sve[sve_key[(dom, sc)]]
    if sc in ("cross_24", "cross_16") and key in validation_rule:
        v = full_validation[dom][validation_rule[key]][0]
        if key != "error_latest":  # the other rules agree between the two fixed-pool summaries; check it
            assert abs(v - selection_summary[dom]["summary"][sc]["methods"][key]["err"]) < 0.005, (dom, key)
        return v
    if key == "BR_mix":
        return brier_ref[dom]["summary"][sc]["methods"]["BR_mix"]["means"]["err"]
    return selection_summary[dom]["summary"][sc]["methods"][key]["err"]


s5 = []
for key, lab in [("raw_nll", "Raw log-loss"), ("ts_nll", "Calibrated log-loss"),
                 ("S_insample_ts", r"\quad Berta's TS-NLL"), ("S_berta", r"\quad Berta's Mix NLL"),
                 ("error_latest", "Validation error"), ("brier", "Raw Brier"),
                 ("ts_brier", "Calibrated Brier"), ("BR_mix", r"\quad Berta's Brier-Ref.")]:
    s5.append(lab + " & " + " & ".join(f"{s5_cell(d, sc, key):.2f}" for d, sc in scopes) + r" \\")
(TAB / "tab_app_scopes.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lccc@{\hskip 14pt}ccc@{}}",
    r"\toprule",
    r"& \multicolumn{3}{c}{Vision} & \multicolumn{3}{c}{Language} \\",
    r"\cmidrule(r{8pt}){2-4}\cmidrule(l){5-7}",
    r"Return rule & one run & one backbone & full pool & one run & one model & full pool \\",
    r"\midrule", *s5, r"\bottomrule", r"\end{tabular}"]) + "\n")

# retraining the 18 language re-selections from their logs, and what a search must store
rp = json.loads((EXP / "winner_retraining.json").read_text())
rr = rp["results"]
assert len(rr) == 18 and abs(rp["mean"]["original_test_error_pp"] - lmean(lambda b: le(b, "raw_nll", "cal_brier"))) < 1e-6
SEARCH_MACROS["ReplayLogged"] = f"{rp['mean']['original_test_error_pp']:.2f}"
SEARCH_MACROS["ReplayMean"] = f"{rp['mean']['replay_test_error_pp']:.2f}"
SEARCH_MACROS["ReplayMaxAbs"] = f"{max(abs(r['delta_test_error_pp']) for r in rr):.2f}"
SEARCH_MACROS["ReplayAgree"] = f"{100 * rp['mean']['test_argmax_agreement']:.1f}"
SEARCH_MACROS["ReplayExact"] = f"{sum(r['delta_test_error_pp'] == 0 for r in rr)}"
bud = [r["pick"]["budget"] for r in rr]
SEARCH_MACROS["ReplayUpdLo"], SEARCH_MACROS["ReplayUpdHi"] = f"{min(bud)}", f"{max(bud)}"
SEARCH_MACROS["ReplayPctLo"], SEARCH_MACROS["ReplayPctHi"] = f"{100 * min(bud) / 9984:.1f}", f"{100 * max(bud) / 9984:.1f}"
# mean updates to retrain the 18 selected checkpoints, and their share of a 9,984-update search
SEARCH_MACROS["ReplayUpdMean"], SEARCH_MACROS["ReplayUpdPct"] = f"{np.mean(bud):.0f}", f"{100 * np.mean(bud) / 9984:.1f}"
# keeping all evaluated rungs instead of the final rung (Figure 2(d))
SEARCH_MACROS["KeepVMax"] = f"{max(abs(f2d['v_val_error']), abs(f2d['v_cal_Brier'])):.2f}"
SEARCH_MACROS["KeepVRaw"], SEARCH_MACROS["KeepVCalNll"] = f"{f2d['v_raw_NLL']:.2f}", f"{f2d['v_cal_NLL']:.2f}"
assert f2d["l_raw_nll"] < 0 and f2d["l_cal_brier"] < 0 and f2d["l_val_err_pp"] > 0
SEARCH_MACROS["KeepLRaw"], SEARCH_MACROS["KeepLCalB"] = f"{-f2d['l_raw_nll']:.2f}", f"{-f2d['l_cal_brier']:.2f}"
SEARCH_MACROS["ReplayMaxMin"] = f"{max(r['wall_s'] for r in rr) / 60:.0f}"
vmb = float(np.mean([r['archive_storage']['val']['gzip_bytes'] for r in rr])) / 1e6
SEARCH_MACROS["ValPredMB"], SEARCH_MACROS["ValPredMBr"] = f"{vmb:.2f}", f"{vmb:.0f}"
a64 = [r["all_64_adapters_bytes"] for r in rr]
SEARCH_MACROS["AdaptAllLo"], SEARCH_MACROS["AdaptAllHi"] = f"{min(a64) / 1e9:.1f}", f"{max(a64) / 1e9:.1f}"
SEARCH_MACROS["AdaptAllMean"] = f"{rp['mean']['all_64_adapters_bytes'] / 1e9:.2f}"
SEARCH_MACROS["AdaptMaxMB"] = f"{max(max(v.values()) for v in rp['adapter_sizes_bytes'].values()) / 1e6:.0f}"


def tx(x, nd=2, plus=False):
    s = f"{abs(x):.{nd}f}"
    return ("$-$" if x < 0 and float(s) != 0 else ("$+$" if plus else "")) + s


# archive gap under the common rule = gap in the best test error an archive holds + gap in selection loss
for dom, gap, best in (
        ("V", vmean(lambda b: vr(b, "raw_NLL", "cal_Brier") - vr(b, "cal_Brier", "cal_Brier")), o_v["raw_NLL"] - o_v["cal_Brier"]),
        ("L", lmean(lambda b: le(b, "raw_nll", "cal_brier") - le(b, "cal_brier", "cal_brier")), o_l["raw_nll"] - o_l["cal_brier"])):
    SEARCH_MACROS[f"ArchGap{dom}"], SEARCH_MACROS[f"ArchBest{dom}"], SEARCH_MACROS[f"ArchSel{dom}"] = tx(gap, plus=True), tx(best, plus=True), tx(gap - best, plus=True)
    print(f"archive gap {dom}: {gap:+.4f} = best {best:+.4f} + selection {gap - best:+.4f}")

# validation-error ties in the 18 raw log-loss language archives, and SMAC's three incumbent modes
tt = json.loads((EXP / "incumbent_and_ties.json").read_text())["stats"]
assert abs(tt["ve_means"]["ve_latest"] - lmean(lambda b: le(b, "raw_nll", "val_err_pp"))) < 1e-6
assert abs(tt["ve_means"]["all_cal_brier"] - lmean(lambda b: le(b, "raw_nll", "cal_brier"))) < 1e-6
assert abs(tt["offline_raw_mean"] - lmean(lambda b: le(b, "raw_nll", "raw_nll"))) < 1e-6
assert tt["native_checks"] == 18 and abs(tt["smac_means"]["highest_observed_budget"] - lmean(lambda b: le(b, "raw_nll", "native"))) < 1e-6
ts = tt["tie_summary"]
SEARCH_MACROS["TieSearches"], SEARCH_MACROS["TieMaxSet"], SEARCH_MACROS["TieFlip"] = f"{ts['with_ties']}", f"{ts['all_size']['max']}", f"{ts['latest_vs_earliest_changed']}"
SEARCH_MACROS["CalBInMinVE"], SEARCH_MACROS["CalBOutMinVE"] = f"{ts['all_cal_brier_in_min_ve']}", f"{18 - ts['all_cal_brier_in_min_ve']}"
tp = tt["paired"]
tie_part = tp["ve_latest minus ve_cal_brier"]
SEARCH_MACROS["TiePart"] = tx(-tie_part["mean_pp"], plus=True)
SEARCH_MACROS["TiePartCI"] = f"{tx(-tie_part['ci95_pp'][1])}, {tx(-tie_part['ci95_pp'][0])}"
out_part = tp["ve_cal_brier minus all_cal_brier"]
SEARCH_MACROS["OutPart"], SEARCH_MACROS["OutPartCI"] = tx(out_part["mean_pp"]), f"{tx(out_part['ci95_pp'][0])}, {tx(out_part['ci95_pp'][1])}"
sm = tt["smac_means"]
SEARCH_MACROS["SmacHob"], SEARCH_MACROS["SmacHb"], SEARCH_MACROS["SmacAny"] = (f"{sm[k]:.2f}" for k in ("highest_observed_budget", "highest_budget", "any_budget"))
SEARCH_MACROS["SmacOffRaw"] = f"{tt['offline_raw_mean']:.2f}"
SEARCH_MACROS["SmacAnyDiff"], SEARCH_MACROS["SmacAnyDiffCfg"] = f"{tt['any_budget_vs_offline_raw']['rung']}", f"{tt['any_budget_vs_offline_raw']['config_id']}"
tie_rows = []
for key, lab in [("ve_latest", r"Validation error, ties to the latest checkpoint"),
                 ("ve_earliest", r"Validation error, ties to the earliest checkpoint"),
                 ("ve_raw_brier", r"Validation error, ties by the raw Brier score"),
                 ("ve_cal_brier", r"Validation error, ties by the calibrated Brier score"),
                 ("all_cal_brier", r"Calibrated Brier score")]:
    d = tp.get(f"{key} minus all_cal_brier")
    diff = rf"{tx(d['mean_pp'], plus=True)} [{tx(d['ci95_pp'][0])}, {tx(d['ci95_pp'][1])}]" if d else "--"
    tie_rows.append(rf"{lab} & {tt['ve_means'][key]:.2f} & {diff} \\")
(TAB / "tab_app_ve_ties.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lcc@{}}", r"\toprule",
    r"Return rule, all rungs & Test error (\%) & Minus calibrated Brier (pp) \\", r"\midrule",
    *tie_rows, r"\bottomrule", r"\end{tabular}"]) + "\n")

# validation size on the fixed pools, every rule and size
validation_summary = {(r["domain"], r["design"]): r for r in json.loads((EXP / "validation_size.json").read_text())["summary"]["by_modality_design"]}
vs_cols = [("vision", d) for d in ("val_100", "val_250", "val_500", "full_val", "val_plus_half_test")] + \
          [("language", d) for d in ("val_100", "val_200", "full_val", "val_plus_half_test")]
vs_rules = [("final_step_VE", "Final, validation error"), ("raw_NLL", "Raw log-loss"), ("cal_NLL", "Calibrated log-loss"),
            ("VE_latest", "Validation error"), ("raw_Brier", "Raw Brier"), ("cal_Brier", "Calibrated Brier")]
vs_best = {c: min(round(validation_summary[c]["means"][k]["test_error_pct"], 2) for k, _ in vs_rules) for c in vs_cols}
vs_rows = []
for k, lab in vs_rules:
    cells = []
    for c in vs_cols:
        v = round(validation_summary[c]["means"][k]["test_error_pct"], 2)
        cells.append(rf"\textbf{{{v:.2f}}}" if v == vs_best[c] else f"{v:.2f}")
    vs_rows.append(lab + " & " + " & ".join(cells[:5]) + " & " + " & ".join(cells[5:]) + r" \\")
assert validation_summary[("vision", "full_val")]["n_val"][0] == 1000 and validation_summary[("language", "full_val")]["n_val"] == [400]
(TAB / "tab_app_valsize.tex").write_text("\n".join([
    r"\begin{tabular}{@{}lccccc@{\hskip 12pt}cccc@{}}", r"\toprule",
    r"& \multicolumn{5}{c}{Vision, 30 pools} & \multicolumn{4}{c}{Language, 18 pools} \\",
    r"\cmidrule(r{6pt}){2-6}\cmidrule(l){7-10}",
    r"Validation examples & 100 & 250 & 500 & 1{,}000 & $+$\,test & 100 & 200 & 400 & $+$\,test \\",
    r"\midrule", *vs_rows, r"\bottomrule", r"\end{tabular}"]) + "\n")
SEARCH_MACROS["ValPlusLangLo"], SEARCH_MACROS["ValPlusLangHi"] = (f"{x}" for x in (min(validation_summary[("language", "val_plus_half_test")]["n_val"]),
                                                              max(validation_summary[("language", "val_plus_half_test")]["n_val"])))
print("wrote tables/tab_app_ve_ties.tex, tables/tab_app_valsize.tex")

(TAB / "search_numbers.tex").write_text("\n".join(rf"\newcommand{{\n{k}}}{{{v}}}" for k, v in SEARCH_MACROS.items()) + "\n")
print("wrote tables/tab_app_scopes.tex, tables/search_numbers.tex:", SEARCH_MACROS)
