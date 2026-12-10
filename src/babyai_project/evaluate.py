"""Evaluate a frozen policy on exactly300unseen seeds in each of two tasks."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import time

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch

from .common import ROOT, config, configure, observation_batch, sha256, write_json
from .models import build_model


def diagnostic_state(env, obs):
    sim = env.unwrapped
    x, y = sim.front_pos
    obj = sim.grid.get(int(x), int(y)) if 0 <= x < sim.width and 0 <= y < sim.height else None
    from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
    color, kind = obs['mission'].split()[-2:]
    matching = ((obs['image'][:, :, 0] == OBJECT_TO_IDX[kind]) &
                (obs['image'][:, :, 1] == COLOR_TO_IDX[color]))
    return {'position': [int(v) for v in sim.agent_pos], 'direction': int(obs['direction']),
            'front_type': obj.type if obj else 'empty', 'front_color': obj.color if obj else None,
            'target_visible': bool(matching.any())}


def run(checkpoint_path, output):
    cfg = config(); configure(0, cfg['torch_threads'])
    checkpoint_path, output = Path(checkpoint_path), Path(output).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError('Checkpoint not found. Restore the optional model pack (docs/ARTIFACTS.md), or provide a checkpoint from your own training.')
    if output.is_relative_to((ROOT / 'results').resolve()):
        raise ValueError('Published results are read-only; choose a new output directory')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    metadata = checkpoint['run_config']
    model = build_model(metadata['variant'])
    model.load_state_dict(checkpoint['state_dict'], strict=True); model.eval()
    output.mkdir(parents=True, exist_ok=False)
    for name, env_id, start in [('s6n3', cfg['env_id'], cfg['test_seed_start']),
                                ('s7n4', cfg['transfer_env_id'], cfg['transfer_seed_start'])]:
        seeds = range(start, start + cfg['evaluation_episodes'])
        envs = [gym.make(env_id) for _ in seeds]
        observations, rows, traces, active = {}, {}, {}, []
        for index, (env, seed) in enumerate(zip(envs, seeds)):
            obs, _ = env.reset(seed=seed)
            observations[index] = obs
            rows[index] = {'environment': env_id, 'environment_seed': seed,
                           'initialization_seed': metadata['initialization_seed'], 'fraction': metadata['fraction'],
                           'mission': obs['mission'], 'target_color': obs['mission'].split()[-2],
                           'target_type': obs['mission'].split()[-1], 'success': False, 'return': 0.,
                           'length': 0, 'terminated': False, 'truncated': False}
            traces[index] = {'environment': env_id, 'environment_seed': seed, 'mission': obs['mission'], 'steps': []}
            active.append(index)
        started = time.perf_counter()
        with torch.inference_mode():
            while active:
                actions = model(*observation_batch([observations[i] for i in active])).argmax(1).numpy()
                next_active = []
                for index, action in zip(active, actions):
                    env = envs[index]
                    trace = diagnostic_state(env, observations[index]); trace['action'] = int(action)
                    obs, reward, terminated, truncated, _ = env.step(int(action))
                    trace['reward'] = float(reward); traces[index]['steps'].append(trace)
                    observations[index] = obs
                    row = rows[index]; row['return'] += float(reward); row['length'] += 1
                    if terminated or truncated:
                        row.update(success=bool(terminated and row['return'] > 0), terminated=bool(terminated), truncated=bool(truncated))
                        final = diagnostic_state(env, obs)
                        row['final_front_type'] = final['front_type']; row['final_front_color'] = final['front_color']
                        row['target_visible_steps'] = sum(t['target_visible'] for t in traces[index]['steps'])
                        traces[index].update(final_state=final, success=row['success'], **{'return': row['return']})
                    else:
                        next_active.append(index)
                active = next_active
        elapsed = time.perf_counter() - started
        with (output / f'episodes_{name}.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows.values())
        with gzip.open(output / f'trajectories_{name}.jsonl.gz', 'wt') as stream:
            for trace in traces.values(): stream.write(json.dumps(trace) + '\n')
        lengths = [r['length'] for r in rows.values() if r['success']]
        summary = {'environment': env_id, 'episodes': len(rows),
                   'success_rate': float(np.mean([r['success'] for r in rows.values()])),
                   'mean_return': float(np.mean([r['return'] for r in rows.values()])),
                   'median_successful_length': float(np.median(lengths)) if lengths else None,
                   'evaluation_seconds': elapsed}
        write_json(output / f'evaluation_{name}.json', summary)
        print(name, summary, flush=True)
        for env in envs: env.close()
    write_json(output / 'evaluation_provenance.json', {
        'checkpoint_sha256': sha256(checkpoint_path), 'variant': metadata['variant'],
        'episodes_per_task': 300, 's6n3_seed_start': cfg['test_seed_start'], 's7n4_seed_start': cfg['transfer_seed_start'],
        'policy': 'greedy argmax;no expert query,action masking,oracle,rescue,memory or adaptation',
        'selection': 'validation action accuracy only;earliest tie;frozen before evaluation'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='A NEW directory outside published results/')
    args = parser.parse_args(); run(args.checkpoint, args.output)
