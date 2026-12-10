"""Shared vocabulary, deterministic execution and portable experiment paths."""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
WORDS = ['<pad>', '<unk>', 'go', 'to', 'the', 'a', 'red', 'green', 'blue',
         'purple', 'yellow', 'grey', 'ball', 'box', 'key']
VOCAB = {word: index for index, word in enumerate(WORDS)}
VARIANTS = ('baseline', 'film', 'spatial_attention')


def configure(seed=0, threads=1):
    for key in list(os.environ):
        if key.lower().endswith('_proxy'):
            os.environ.pop(key)
    os.environ['NO_PROXY'] = '*'
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def config():
    return json.loads((ROOT / 'configs/experiment.json').read_text())


def encode_mission(mission):
    words = mission.lower().split()
    if len(words) != 5 or any(word not in VOCAB for word in words):
        raise ValueError(f'Unexpected fixed-grammar mission: {mission}')
    return np.array([VOCAB[word] for word in words], dtype=np.int64)


def observation_batch(observations):
    return (torch.from_numpy(np.stack([obs['image'] for obs in observations])),
            torch.from_numpy(np.stack([encode_mission(obs['mission']) for obs in observations])),
            torch.tensor([obs['direction'] for obs in observations], dtype=torch.long))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def run_path(root, variant, fraction, seed):
    return Path(root) / variant / f'fraction_{round(fraction * 100):03d}' / f'seed_{seed}'


def validate_run(variant, seed, fraction):
    if variant not in VARIANTS or seed not in (0, 1, 2) or fraction not in (.2, .5, 1.):
        raise ValueError('Use a listed model, initialization0/1/2 and fraction0.2/0.5/1.0')
    if variant == 'film' and fraction != 1.:
        raise ValueError('This released experiment contains only full-data FiLM runs')
