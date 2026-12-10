# GitHub repository and updates

Target repository: [YuxiZhao393/BabyAI](https://github.com/YuxiZhao393/BabyAI), branch `main`. The core snapshot excludes model binaries and videos. The zip contains the same public files without local `.git` metadata or caches.

For GitHub's web interface, use files from the **core repository zip**. Include hidden configuration files such as `.gitignore`, `.gitattributes` and `.github/`. The web uploader does not apply your local `.gitignore`; avoid uploading the entire local working folder when it still contains ignored weights/video. The supplied core zip already omits those files. Review existing files before replacing them.

For new development, clone the repository first, configure your own Git author identity if needed, and commit only the intended changes:

```bash
git clone https://github.com/YuxiZhao393/BabyAI.git
cd BabyAI

# Make and review your changes, then:
git add .
git diff --cached --stat
git commit -m "Describe the change"
git push -u origin main
```

The checked-in `results/` directory contains the curated scientific records and is intentionally tracked. New outputs belong in ignored `runs/`. No installed environments, course templates or historical experiment archives need uploading.

All model-weight and video extensions are ignored. The 21 checkpoints and demo remain available locally but are not staged. If desired, attach `babyai-language-grounding-models.zip` and `babyai-language-grounding-demo.zip` to a GitHub Release. [Restore/verify optional files](ARTIFACTS.md).

`python3 scripts/check_repository.py` is also run by the GitHub workflow and uses only the standard library. It verifies the frozen artifact hashes and fixed evaluation seeds. Source/data scientific checks require the pinned experiment environment and `python -m babyai_project.verify`.

The owner has not yet selected a project licence. Add the desired `LICENSE` and update the README if licensing the code/data/checkpoints for reuse. Third-party sources and the synthetic demo narration are documented separately in `THIRD_PARTY.md`.
