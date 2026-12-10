# Data, training and evaluation protocol

## Task and inputs

Training task: `BabyAI-GoToLocalS6N3-v0`. Transfer task: `BabyAI-GoToLocalS7N4-v0`, evaluated without additional training. S6/S7 room sizes include the boundary walls. The policy input is always a symbolic `7×7×3` local view, a five-token instruction and a four-way direction. The image channels encode object, colour and state, not RGB intensities.

Success means standing in front of, and facing, an object matching the instruction. Actions are turn left, turn right, move forward, pick up, drop, toggle and done. The GoTo task primarily uses the first three. The evaluator uses greedy argmax without action masking, expert queries, rescue heuristics or policy memory.

## Shared expert budget

The official BabyAIBot generated 5,000 successful S6 episodes, with no failed attempts in the released collection. Episode indices, environment seeds and action offsets are in `data/episodes.csv`.

| Split | Episodes | Labelled actions | Purpose |
|---|---:|---:|---|
| Train | 4,000 | 14,699 | Parameter updates |
| Validation | 500 | 1,856 | Early stopping and checkpoint selection |
| Held-out | 500 | 1,860 | Offline expert-action agreement only |

All splits are disjoint by episode/environment seed. Nested 20/50/100% subsets use 800/2,000/4,000 training episodes. All methods reuse these same subsets and splits; additional experts are not collected per model.

## Training and selection

- Adam, learning rate 0.001, weight decay 0, batch 256.
- At most30 epochs, patience 5 for no strict validation-accuracy improvement.
- Checkpoint: highest validation action accuracy; earliest tie.
- Training initializations 0/1/2; deterministic one-thread CPU execution.
- Uniform shuffle without replacement, with the same data-loader generator seed 12345.
- Model parameters begin from the same shared tensors. Added FiLM generators and the attention query have zero weights/biases, giving identity modulation.
- The same epoch cap is a prescribed budget cap, not equal executed epochs or equal optimizer updates across data sizes.

Training uses cross-entropy on expert actions, not environment rewards. Mean return is an evaluation metric. The environment gives zero intermediate rewards, successful terminal reward `1−0.9*steps/limit` and zero for failure. Default limits are36 (S6) and49 (S7); they are not extended.

## Fixed final display list

| Task | Environment seeds | Episodes per model |
|---|---|---:|
| S6N3 | 5,000,000–5,000,299 | 300 |
| S7N4 | 6,000,000–6,000,299 | 300 |

These lists were defined by the project, not supplied as an official instructor test file. They are the same V2 lists for all released results. Three policies per condition generate900 rollouts/task on300 distinct layouts, not900 independent models. Weights were frozen before these evaluations. This is a selected three-method release from a larger historical exploration, not a claim that this subset was the only experiment or the sole original preregistered test.

## Metrics and uncertainty

| Metric | Calculation | Unit |
|---|---|---|
| Primary S6 success | Successful episodes /300 | % |
| S7 transfer success | Same calculation; no S7 training | % |
| Mean return | Mean of summed rewards, including failures | Reward |
| Median successful length | Per-policy median action count among successes only | Steps |
| Held-out action accuracy | Predicted actions matching expert labels /1,860 | % |
| Data efficiency | Success at800/2,000/4,000 training episodes | % versus episodes |

Success is `terminated and accumulated_return>0`. Timeout is a failure. Held-out expert trajectories are separate from validation and from the300 online evaluation layouts; the test layouts do not require expert trajectories.

Compute each policy's metric first, then mean and **sample SD** over three initializations. For paired differences, subtract the baseline success rate from the treatment success rate separately for initializations 0/1/2 on the same layout list. The unadjusted95%Student-t interval is `mean(d) ±4.302652729911275*SD(d)/sqrt(3)` in percentage points. No900-episode independence assumption or multiplicity adjustment is used.
