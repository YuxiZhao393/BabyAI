"""Explicitly refresh hashes after intentionally updating released artifacts."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def main():
    target=ROOT/'results/artifact_manifest.json'
    checkpoints=json.loads((ROOT/'results/checkpoints.json').read_text())
    optional={row['checkpoint']:row['checkpoint_sha256'] for row in checkpoints}
    demo=json.loads((ROOT/'assets/demo/demo_verification.json').read_text())
    optional['assets/demo/BabyAI_Demo_Narrated_1080p.mp4']=demo['video_sha256']
    (ROOT/'results/optional_artifact_manifest.json').write_text(json.dumps(optional,indent=2)+'\n')
    optional_extensions={'.pt','.pth','.ckpt','.safetensors','.mp4','.mov','.mkv','.webm','.avi'}
    files=[p for folder in ['data','results','assets'] for p in (ROOT/folder).rglob('*')
           if p.is_file() and p!=target and p.suffix.lower() not in optional_extensions]
    files += [ROOT/'configs/experiment.json',ROOT/'docs/reproduction_verification.json',ROOT/'docs/qualitative_verification.json']
    manifest={str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
    target.write_text(json.dumps(manifest,indent=2)+'\n')
    print('Updated core-artifact manifest:',len(manifest),'files;',len(optional),'optional model/video hashes kept separately.')


if __name__=='__main__':main()
