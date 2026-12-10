"""Recompute tables and paired uncertainty directly from published raw episodes."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

from .common import ROOT, write_json


def read_csv(path):
    with Path(path).open() as stream: return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def analyze(runs_root, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows, missions = [], []
    for path in sorted(Path(runs_root).rglob('training_summary.json')):
        run = path.parent
        meta = json.loads((run / 'run_config.json').read_text())
        training = json.loads(path.read_text())
        for env in ('s6n3', 's7n4'):
            episodes = read_csv(run / 'evaluation' / f'episodes_{env}.csv')
            start = 5000000 if env == 's6n3' else 6000000
            assert sorted(int(e['environment_seed']) for e in episodes) == list(range(start, start + 300))
            successes = [e for e in episodes if e['success'] == 'True']
            evaluation = json.loads((run / 'evaluation' / f'evaluation_{env}.json').read_text())
            rows.append({'variant': meta['variant'], 'fraction': meta['fraction'], 'seed': meta['initialization_seed'],
                         'env': env, 'episodes': len(episodes), 'success_rate': len(successes) / len(episodes),
                         'mean_return': mean(float(e['return']) for e in episodes),
                         'median_successful_length': median(int(e['length']) for e in successes),
                         'heldout_action_accuracy': training['heldout_action_metrics']['accuracy'],
                         'validation_accuracy': training['best_validation_accuracy'], 'best_epoch': training['best_epoch'],
                         'epochs_completed': training['epochs_completed'], 'parameters': meta['parameter_count'],
                         'training_seconds': training['training_seconds'], 'rollout_seconds': evaluation['evaluation_seconds']})
            if float(meta['fraction']) == 1.:
                cells = sorted({(e['target_color'], e['target_type']) for e in episodes})
                for color, kind in cells:
                    subset = [e for e in episodes if (e['target_color'], e['target_type']) == (color, kind)]
                    missions.append({'variant': meta['variant'], 'seed': meta['initialization_seed'], 'env': env,
                                     'color': color, 'object': kind, 'episodes': len(subset),
                                     'success_rate': sum(e['success'] == 'True' for e in subset) / len(subset)})
    summaries, pairs = [], []
    for variant, fraction, env in sorted({(r['variant'], r['fraction'], r['env']) for r in rows}):
        group = sorted([r for r in rows if (r['variant'], r['fraction'], r['env']) == (variant, fraction, env)], key=lambda r:r['seed'])
        assert [r['seed'] for r in group] == [0, 1, 2]
        item = {'variant': variant, 'fraction': fraction, 'env': env, 'independent_training_runs': 3, 'episodes_per_run': 300}
        for key in ('success_rate', 'mean_return', 'median_successful_length', 'heldout_action_accuracy', 'training_seconds', 'rollout_seconds'):
            values = [r[key] for r in group]; item[key + '_mean'] = mean(values); item[key + '_sd'] = stdev(values)
        summaries.append(item)
        if variant != 'baseline':
            base = sorted([r for r in rows if (r['variant'],r['fraction'],r['env']) == ('baseline',fraction,env)],key=lambda r:r['seed'])
            delta = [100 * (a['success_rate'] - b['success_rate']) for a,b in zip(group,base)]
            half = 4.302652729911275 * stdev(delta) / 3**.5
            pairs.append({'variant': variant, 'reference': 'baseline', 'fraction': fraction, 'env': env,
                          'mean_gain_pp': mean(delta), 'seed_sd_pp': stdev(delta),
                          'paired_t95_low_pp': mean(delta)-half, 'paired_t95_high_pp': mean(delta)+half,
                          **{f'seed_{s}_gain_pp': d for s,d in enumerate(delta)}})
    for name, table in [('per_run.csv',rows),('summary.csv',summaries),('paired_comparisons.csv',pairs),('mission_breakdown.csv',missions)]:
        write_csv(output / name, table)
    write_json(output / 'statistics.json', {'independent_unit':'training initialization','runs_per_condition':3,
        'sd':'sample standard deviation;ddof1','ci':'paired Student-t over3seed differences;df2;t=.975quantile4.302652729911275;unadjusted',
        'seeds_per_task':300,'training_runs':len(rows)//2,'evaluation_episodes':sum(r['episodes'] for r in rows),
        'selection':'published subset of a larger exploration;not a claim that no other methods were tested'})
    print(f'Analyzed {len(rows)//2} training runs / {sum(r["episodes"] for r in rows)} evaluation episodes into {output}')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs-root',type=Path,default=ROOT/'results/runs')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/analysis')
    args=parser.parse_args();analyze(args.runs_root,args.output)
