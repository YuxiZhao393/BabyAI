"""Dependency-free public-snapshot checks; also used by the GitHub workflow."""
from pathlib import Path
import csv
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    manifest=json.loads((ROOT/'results/artifact_manifest.json').read_text())
    for relative,expected in manifest.items():
        assert not Path(relative).is_absolute() and '..' not in Path(relative).parts,relative
        path=ROOT/relative
        assert path.is_file() and not path.is_symlink(),relative
        assert sha(path)==expected,relative
    checkpoints=json.loads((ROOT/'results/checkpoints.json').read_text());assert len(checkpoints)==21
    optional=json.loads((ROOT/'results/optional_artifact_manifest.json').read_text())
    optional_present=0
    for relative,expected in optional.items():
        path=ROOT/relative
        if path.exists():
            assert path.is_file() and not path.is_symlink() and sha(path)==expected,relative
            optional_present+=1
    episodes=0
    for row in checkpoints:
        assert row['variant'] in ['baseline','film','spatial_attention']
        checkpoint=ROOT/row['checkpoint']
        assert optional[row['checkpoint']]==row['checkpoint_sha256']
        for env,start in [('s6n3',5000000),('s7n4',6000000)]:
            with (checkpoint.parent/'evaluation'/f'episodes_{env}.csv').open() as stream:rows=list(csv.DictReader(stream))
            assert len(rows)==300
            assert sorted(int(r['environment_seed']) for r in rows)==list(range(start,start+300))
            episodes+=len(rows)
    assert episodes==12600
    forbidden=['.venv','.tts_env','.vendor','__pycache__','exploration_v1','evaluation_fresh']
    for path in ROOT.rglob('*'):
        if any(part in ['.git','runs','.cache','.venv','__pycache__'] for part in path.relative_to(ROOT).parts):continue
        assert not path.is_symlink(),path
        assert not any(part in forbidden for part in path.relative_to(ROOT).parts),path
        if path.is_file():assert path.stat().st_size<10*1024*1024,path
    print(f'REPOSITORY CHECK PASS:{len(manifest)}core artifact hashes;21model records;42rawCSVs;{episodes}episodes;{optional_present}/22optional files present and verified.')


if __name__=='__main__':main()
