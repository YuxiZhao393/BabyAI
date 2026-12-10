# Sources and third-party notices

- **MiniGrid / BabyAI and BabyAIBot:** installed as a pinned dependency, not vendored. Source: https://github.com/Farama-Foundation/Minigrid. The installed upstream package carries its own licence. No licence for this project's original code is inferred from a dependency's licence.
- **FiLM:** mechanism reference, *FiLM: Visual Reasoning with a General Conditioning Layer*, https://arxiv.org/abs/1709.07871. The released small-model implementation and residual identity initialization are documented in `src/babyai_project/models.py`.
- **BabyAI platform:** https://arxiv.org/abs/1810.08272. Reported scores here are local course-baseline experiments, not original-paper benchmark reproductions.
- **Demo narration:** synthetic English voice, Piper 1.3.0 / `en_US-lessac-high`, for the academic presentation. Engine: https://github.com/OHF-Voice/piper1-gpl. Voice model card and its dataset/licence links: https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_US/lessac/high. The engine, installed environment and voice weights are not redistributed. Source URLs/hashes are in `assets/demo/tts_sources.json`. Visual regeneration reuses the already supplied audio track.
- **Fonts:** the optional video renderer uses the locally installed Cantarell font. Font files are not redistributed. Result plots use Matplotlib's available DejaVu Sans.
- **Course materials:** the course handbook, presentation template, university branding and team identity fields are not included in this public-ready code snapshot.

The repository does not currently assign a licence to project-authored code, generated demonstrations or checkpoints. The owner can add their chosen `LICENSE` before public reuse; this notice does not grant rights on their behalf.
