"""Report paired score transfers and descriptive held-out reference selections."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


METHOD_COL = {'ts_nll': 'ts_nll_oof', 'ts_brier': 'ts_brier_oof_same_beta'}


def fnum(x):
    if isinstance(x, (np.integer, np.floating)):
        return x.item()
    raise TypeError(type(x))


def selected(g, col, step):
    return g.sort_values([col, 'state_id', step], kind='stable').iloc[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--states', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    state_outputs, pair_outputs = [], []
    examples = pd.concat([pd.read_csv(args.states/f'{d}_examples.csv.gz')
                          for d in ('vision', 'llm')], ignore_index=True)
    for domain in ('vision', 'llm'):
        states = pd.read_csv(args.states/f'{domain}_states_3seed.csv.gz')
        step = 'epoch' if domain == 'vision' else 'step'
        for (task, seed), g in states.groupby(['task', 'seed'], sort=True):
            val = {m: selected(g, c, step) for m, c in METHOD_COL.items()}
            ref = {m: selected(g, c, step) for m, c in [('ts_nll','cal_nll'),('ts_brier','cal_brier')]}
            dv = val['ts_brier'].test_err_pp - val['ts_nll'].test_err_pp
            dt = ref['ts_brier'].test_err_pp - ref['ts_nll'].test_err_pp
            rec = dict(domain=domain, task=task, seed=int(seed), validation_selected_error_gap=dv,
                       empirical_test_reference_component=dt,
                       validation_to_test_reference_shift=dv-dt,
                       n_states=len(g), val_to_test_same_nll=int((val['ts_nll'].state_id,val['ts_nll'][step])==(ref['ts_nll'].state_id,ref['ts_nll'][step])),
                       val_to_test_same_brier=int((val['ts_brier'].state_id,val['ts_brier'][step])==(ref['ts_brier'].state_id,ref['ts_brier'][step])))
            for m in val:
                for prefix, rows in [('val',val), ('ref',ref)]:
                    rec[f'{prefix}_{m}_state'] = str(rows[m].state_id)+'@'+str(int(rows[m][step]))
                    rec[f'{prefix}_{m}_error'] = rows[m].test_err_pp
            state_outputs.append(rec)
            ex = examples[(examples.domain==domain)&(examples.task==task)&(examples.seed==seed)]
            same = (val['ts_nll'].state_id,val['ts_nll'][step]) == (val['ts_brier'].state_id,val['ts_brier'][step])
            pair = dict(domain=domain,task=task,seed=int(seed),same_state=same,n_val=int(g.n_val.iloc[0]),
                        published_test_error_gap=float(dv))
            for role in ('validation','test'):
                a = ex[(ex.winner_method=='ts_nll')&(ex.split==role)].sort_values('example_index')
                b = ex[(ex.winner_method=='ts_brier')&(ex.split==role)].sort_values('example_index')
                assert len(a)==len(b) and len(a)>0
                assert np.array_equal(a[['example_index','label']].values,b[['example_index','label']].values)
                delta = np.column_stack([b.ts_nll.to_numpy()-a.ts_nll.to_numpy(),
                                         b.ts_brier.to_numpy()-a.ts_brier.to_numpy(),
                                         100.*(a.correct.to_numpy()-b.correct.to_numpy())])
                for idx, field in enumerate(('nll','brier','error_pp')):
                    pair[f'{role}_{field}_gap'] = float(delta[:,idx].mean())
                pair[f'{role}_n'] = len(a)
            pair['test_scores_opposite'] = bool(pair['test_nll_gap']>0 and pair['test_brier_gap']<0)
            pair['test_both_prefer_brier_pick'] = bool(pair['test_nll_gap']<0 and pair['test_brier_gap']<0)
            pair['test_both_prefer_nll_pick'] = bool(pair['test_nll_gap']>0 and pair['test_brier_gap']>0)
            pair_outputs.append(pair)
            print(domain,task,seed,flush=True)
    state_df=pd.DataFrame(state_outputs)
    pair_df=pd.DataFrame(pair_outputs)
    state_df.to_csv(args.output/'empirical_score_reference.csv',index=False)
    pair_df.to_csv(args.output/'winner_score_transfer.csv',index=False)
    summary={}
    for domain in ('vision','llm'):
        ss=state_df[state_df.domain==domain]
        pp=pair_df[(pair_df.domain==domain)&(~pair_df.same_state)]
        summary[domain]=dict(
            fullpool_reference=ss[['validation_selected_error_gap','empirical_test_reference_component','validation_to_test_reference_shift']].mean().to_dict(),
            reference_same_nll=int(ss.val_to_test_same_nll.sum()),reference_same_brier=int(ss.val_to_test_same_brier.sum()),
            different_winner_panels=len(pp),
            pair_mean=pp[['validation_nll_gap','test_nll_gap','validation_brier_gap','test_brier_gap','test_error_pp_gap']].mean().to_dict(),
            pair_counts={c:int(pp[c].sum()) for c in ['test_scores_opposite','test_both_prefer_brier_pick','test_both_prefer_nll_pick']})
    (args.output/'score_transfer_summary.json').write_text(json.dumps(summary,indent=2,default=fnum)+'\n')
    print(json.dumps(summary,indent=2,default=fnum))


if __name__=='__main__':
    main()
