"""Read-only scientific checks for all released models, data and result tables."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .analyze import analyze, read_csv
from .common import ROOT, config, configure, sha256
from .data import load, transition_indices
from .models import build_model
from .train import action_metrics


def main(require_weights=False):
    cfg=config();configure()
    assert cfg['epochs']==30 and cfg['evaluation_episodes']==300
    manifest,episodes,tensors=load()
    assert len(episodes)==5000 and len(tensors[-1])==18415
    split={key:set(manifest['splits'][key]) for key in ('train','validation','heldout')}
    assert [len(split[k]) for k in split]==[4000,500,500]
    assert not (split['train']&split['validation'] or split['train']&split['heldout'] or split['validation']&split['heldout'])
    assert set.union(*split.values())==set(range(5000))
    subsets=manifest['nested_training_subsets']
    assert set(subsets['0.2'])<=set(subsets['0.5'])<=set(subsets['1.0'])==split['train']
    assert [len(subsets[k]) for k in ('0.2','0.5','1.0')]==[800,2000,4000]
    ids=transition_indices(episodes,manifest['splits']['heldout'])
    assert len(ids)==1860
    expert_seeds={int(e['env_seed']) for e in episodes}
    assert len(expert_seeds)==5000 and not expert_seeds.intersection(range(5000000,5000300))
    assert not expert_seeds.intersection(range(6000000,6000300))
    batch=tuple(t[ids[:32]] for t in tensors[:-1])
    for seed in (0,1,2):
        configure(seed);base=build_model('baseline')
        for variant in ('film','spatial_attention'):
            configure(seed);model=build_model(variant)
            assert all(torch.equal(t,model.state_dict()[name]) for name,t in base.state_dict().items())
            with torch.inference_mode():assert torch.equal(base(*batch),model(*batch))
    loader=DataLoader(TensorDataset(*(t[ids] for t in tensors)),batch_size=256,shuffle=False,num_workers=0)
    checkpoints=json.loads((ROOT/'results/checkpoints.json').read_text());assert len(checkpoints)==21
    missing=[item['checkpoint'] for item in checkpoints if not (ROOT/item['checkpoint']).exists()]
    if require_weights and missing:
        raise SystemExit('Full checkpoint verification requires the optional model pack. Unpack babyai-language-grounding-models.zip into the repo root; see docs/ARTIFACTS.md.')
    weights_verified=0
    for item in checkpoints:
        path=ROOT/item['checkpoint']
        summary=json.loads((path.parent/'training_summary.json').read_text())
        if path.exists():
            assert sha256(path)==item['checkpoint_sha256']
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            model=build_model(item['variant']);model.load_state_dict(checkpoint['state_dict'],strict=True)
            metrics=action_metrics(model,loader)
            assert metrics['accuracy']==summary['heldout_action_metrics']['accuracy']
            assert abs(metrics['loss']-summary['heldout_action_metrics']['loss'])<1e-8
            assert checkpoint['epoch']==summary['best_epoch']
            weights_verified+=1
        history=read_csv(path.parent/'history.csv')
        assert len(history)==summary['epochs_completed']<=30
        best=max(float(r['validation_accuracy']) for r in history)
        earliest=next(int(r['epoch']) for r in history if float(r['validation_accuracy'])==best)
        assert earliest==summary['best_epoch']
    with tempfile.TemporaryDirectory(prefix='babyai_verified_tables_') as temp:
        analyze(ROOT/'results/runs',Path(temp))
        for name in ('per_run.csv','summary.csv','paired_comparisons.csv','mission_breakdown.csv'):
            assert read_csv(Path(temp)/name)==read_csv(ROOT/'results/tables'/name),name
    print(f'SCIENTIFIC VERIFICATION PASS:42×300fixed-seed evaluations;split isolation;identity initialization;checkpoint rules;tables;{weights_verified}/21optional checkpoints and held-out metrics verified.')
    if missing:
        print(f'{len(missing)}optional weights absent:neural checkpoint/held-out rechecks skipped for these models;published records remain checked.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-weights',action='store_true',help='Require all21optional model files and verify their held-out metrics')
    main(parser.parse_args().require_weights)
