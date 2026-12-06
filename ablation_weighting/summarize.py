"""Summarize validation-selected test F1 and paired seed differences."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(root):
    groups = {}
    for path in sorted(Path(root).glob('*/best_valid_metrics.json')):
        cfg = json.loads((path.parent/'resolved_config.json').read_text())
        mode, seed = cfg['weighting_mode'], cfg['seed']
        values = groups.setdefault(mode,{})
        if seed in values:
            raise ValueError(f'Duplicate run for {mode}, seed {seed}')
        values[seed] = json.loads(path.read_text())['test_main_f1_binary'] * 100
    def stats(values):
        values=list(values)
        return dict(n=len(values),mean=statistics.mean(values),
                    std=statistics.stdev(values) if len(values)>1 else None)
    result={'unit':'F1 percentage points','variants':{},'paired_differences':{}}
    for mode,values in groups.items():result['variants'][mode]=dict(stats(values.values()),by_seed=values)
    for high,low in [('static','uniform'),('dynamic','static'),('gumbel','dynamic')]:
        if high in groups and low in groups:
            seeds=sorted(groups[high].keys() & groups[low].keys())
            if seeds:
                diffs={seed:groups[high][seed]-groups[low][seed] for seed in seeds}
                result['paired_differences'][f'{high}-{low}']=dict(stats(diffs.values()),by_seed=diffs)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',default=str(Path(__file__).resolve().parent/'runs'))
    args=parser.parse_args()
    print(json.dumps(summarize(args.runs),indent=2))
