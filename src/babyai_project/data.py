"""Load or regenerate the single shared expert-demonstration budget."""
import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401
import numpy as np
import torch
from minigrid.utils.baby_ai_bot import BabyAIBot

from .common import ROOT, config, configure, encode_mission, sha256, write_json


def load(data_dir=None):
    directory = Path(data_dir) if data_dir else ROOT / 'data'
    manifest = json.loads((directory / 'manifest.json').read_text())
    for filename, key in [('demonstrations.npz', 'dataset_sha256'), ('episodes.csv', 'episodes_sha256')]:
        if sha256(directory / filename) != manifest[key]:
            raise ValueError(f'Dataset hash mismatch: {filename}')
    with (directory / 'episodes.csv').open() as stream:
        episodes = list(csv.DictReader(stream))
    with np.load(directory / 'demonstrations.npz', allow_pickle=False) as arrays:
        tensors = [torch.from_numpy(arrays[key].copy()) for key in ('image', 'mission', 'direction', 'action')]
    return manifest, episodes, tensors


def transition_indices(episodes, ids):
    return np.concatenate([np.arange(int(episodes[i]['start']), int(episodes[i]['end'])) for i in ids])


def generate(output):
    cfg = config()
    configure()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    env = gym.make(cfg['env_id'])
    images, missions, directions, actions, episodes = [], [], [], [], []
    seed = 0
    while len(episodes) < cfg['demo_episodes']:
        if seed >= cfg['test_seed_start']:
            raise RuntimeError('Expert seed pool would overlap evaluation seeds')
        obs, _ = env.reset(seed=seed)
        bot = BabyAIBot(env.unwrapped)
        last_action, total, error = None, 0., None
        trajectory = []
        terminated = truncated = False
        try:
            for _ in range(env.unwrapped.max_steps):
                action = int(bot.replan(last_action))
                trajectory.append((obs['image'].copy(), encode_mission(obs['mission']), obs['direction'], action))
                obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                last_action = action
                if terminated or truncated:
                    break
        except (AssertionError, RuntimeError, RecursionError) as exc:
            error = str(exc)
        if terminated and total > 0 and error is None:
            begin = len(actions)
            for image, tokens, direction, action in trajectory:
                images.append(image); missions.append(tokens); directions.append(direction); actions.append(action)
            episodes.append({'episode_id': len(episodes), 'env_seed': seed, 'mission': obs['mission'],
                             'start': begin, 'end': len(actions), 'length': len(trajectory), 'return': total})
        seed += 1
    env.close()
    order = np.random.default_rng(cfg['split_seed']).permutation(len(episodes))
    split = {'train': order[:4000], 'validation': order[4000:4500], 'heldout': order[4500:]}
    for name, ids in split.items():
        for i in ids: episodes[int(i)]['split'] = name
    train_order = np.random.default_rng(cfg['subset_seed']).permutation(split['train'])
    np.savez_compressed(output / 'demonstrations.npz', image=np.stack(images), mission=np.stack(missions),
                        direction=np.array(directions, dtype=np.int64), action=np.array(actions, dtype=np.int64))
    with (output / 'episodes.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(episodes[0])); writer.writeheader(); writer.writerows(episodes)
    write_json(output / 'manifest.json', {
        'successful_expert_episodes': len(episodes), 'total_transitions': len(actions),
        'attempted_episodes': seed, 'failed_attempts': seed - len(episodes),
        'splits': {name: ids.tolist() for name, ids in split.items()},
        'nested_training_subsets': {str(f): train_order[:int(4000 * f)].tolist() for f in (.2, .5, 1.)},
        'dataset_sha256': sha256(output / 'demonstrations.npz'), 'episodes_sha256': sha256(output / 'episodes.csv')})
    print(f'Generated {len(episodes)} successful episodes / {len(actions)} transitions in {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='A NEW directory; the included data stay unchanged')
    generate(parser.parse_args().output)
