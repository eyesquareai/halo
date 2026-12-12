# Learning to solve register programs with verifier-guided RSI

**Team Name:** Eyesquare AI<br>
**Team Members:** Ray Lao, Matthew Cheng<br>
Team lead: @eyesquareai

This submission is for the White Circle Halo Competition, post-training track `ft-gemma`. We post-trained `google/gemma-4-26B-A4B-it` to synthesize short register programs for synthetic arithmetic puzzles. The central question was not whether a model can memorize answers, but whether an exact verifier can turn the model's own successful attempts into better training data for the next generation.

The adopted stage 9 model solved **113/384 (29.427%)** held-out puzzles under greedy decoding, compared with **6/384 (1.562%)** for the base model, **98/384 (25.521%)** for stage 8, **99/384 (25.781%)** for soup78, and **102/384 (26.562%)** for moonshot. Stage 9 is adopted; merge and Hugging Face upload of merged-stage9 are pending, and moonshot remains the published checkpoint (merged-moonshot, private: false) until that upload completes. The soup-moonshot probe scored 96/384 and was rejected. The >120/384 target was not reached.

## The task and why it is difficult

Each standard puzzle gives three starting registers, `R0`, `R1`, and `R2`, with integer values from 2 to 20. The model must produce three target values in at most eight steps. A step chooses two existing registers, applies one of `+`, `-`, `*`, or `/`, writes the result to a new register, and states the resulting value:

```text
STEP1: R3 = R0 * R1 = value
STEP2: R4 = R3 - R2 = value
...
DONE
```

The generator first builds a six-step program. For the standard distribution, the targets are the values originally placed in registers `R5`, `R7`, and `R8`; the other generated registers are hidden helpers. The prompt reveals only the starts and targets, not the helper values or the gold path. The model therefore has to invent useful intermediates rather than merely continue a visible calculation.

This is harder than ordinary arithmetic for several interacting reasons:

- **Multi-target planning.** Solving one target greedily can consume steps or create intermediates that do not help the other two. Good solutions often need shared helpers chosen before their value is obvious.
- **Hidden intermediates.** Three of the six generated values are helpers and are not named in the prompt. The model must infer which intermediate values would make several targets reachable.
- **A tight step budget.** The gold program uses six steps and the answer limit is eight. There is room for an alternative route, but not for solving each target independently with a long chain.
- **Exact arithmetic.** Every claimed intermediate value must be correct. A single arithmetic error invalidates the program even if the intended strategy was sound.
- **Exact division.** Division is legal only when it divides exactly; approximate or floor division is rejected.
- **Register discipline.** Each step may use only registers that already exist, must write to a fresh register, and must keep step numbering and the final `DONE` marker valid.
- **Reuse versus novelty.** Reusing a register can save steps, but the model must remember which values exist and which combinations remain useful several steps later.
- **No partial credit in the headline metric.** A program that reaches two of three targets is still unsolved. This makes completion and stopping behaviour as important as finding a promising start.

The base model solved only 6 of 384 puzzles. That low starting point is informative: general language and arithmetic ability do not automatically become reliable program synthesis when the model must plan, calculate, track state, and finish inside a formal grammar.

## What learning to solve this demonstrates

The result is evidence for a specific, bounded capability: verifier-guided post-training can improve a model's ability to generate exact, multi-step programs under constraints. It does **not** establish general intelligence, broad mathematical reasoning, or performance on the real Santa leaderboard.

Within that boundary, the experiment demonstrates several transferable ideas:

1. **A verifier can create curriculum.** When a task has a cheap exact checker, sampled attempts can be filtered without human labels. Correct self-generated trajectories become training data; failed attempts can identify where the model is close but incomplete.
2. **The model can learn from its own distribution.** Rejection sampling selected programs the current model could already sometimes produce. Training on those programs made successful behaviour more likely under greedy decoding.
3. **Near misses carry useful information.** Stages 7 and 8 improved after giving extra weight to solved trajectories for prompts where the model also produced a two-target near miss. Those prompts mark a capability boundary: the model had part of the plan, but needed the completing route reinforced.
4. **Shortest is not always most learnable.** A deterministic solver produced short canonical paths in stage 6, yet performance fell sharply. Paths that are optimal for a solver may use helpers that are unnatural or hard for the model to predict. Training data should be correct, but also reachable from the model's current policy.
5. **Partial progress can mislead.** Prefix training improved some format and arithmetic measures but worsened completion within eight steps. Optimizing a proxy—reaching a subset of targets—can weaken the full-task objective.
6. **Program synthesis is a useful RSI testbed.** The task combines search, state tracking, exact execution, and a clear success criterion. Similar verifier-guided loops could apply to code repair, formal proof steps, spreadsheet formulas, robot action sequences, or scientific experiment plans where outcomes can be checked automatically. Those transfers remain hypotheses until tested in their own domains.

## Evaluation protocol

All headline results use the same protocol:

- 128 held-out synthetic puzzles for each seed: 42, 43, and 44.
- Puzzle identities are disjoint from training and rejection-sampling prompts. Identity is the exact starts-plus-targets combination.
- Decoding is greedy; there is no test-time search, repair, verifier feedback, or best-of-k selection in the reported eval.
- The verifier parses every step, checks register existence and freshness, recomputes arithmetic, enforces exact division, allows at most eight steps, requires `DONE`, and checks that all three targets were produced.
- Exact-match rate was 0 throughout. Solved answers were verifier-valid alternative programs, not copies of the generator's gold program.

This protocol separates model improvement from harness improvement. Sampling and verification are used between training generations, but the evaluated model must solve each held-out puzzle in one greedy generation.

## Results at a glance

```text
Base       6  |██
Stage 1   60  |████████████████████
Stage 2   72  |████████████████████████
Stage 3   89  |██████████████████████████████
Stage 4   82  |███████████████████████████
Stage 5   86  |█████████████████████████████
Soup345   89  |██████████████████████████████
Stage 6   71  |████████████████████████
Stage 7   95  |████████████████████████████████
Stage 8   98  |█████████████████████████████████
Soup78    99  |█████████████████████████████████
Moonshot 102  |██████████████████████████████████
Soup-moonshot 96 |████████████████████████████████
Stage 9  113  |█████████████████████████████████████
```

| Model / candidate | Seed 42 | Seed 43 | Seed 44 | Total solved | Solved rate | Status |
|---|---:|---:|---:|---:|---:|---|
| Base | 3/128 | 2/128 | 1/128 | 6/384 | 1.562% | Baseline |
| Stage 1: trajectory SFT | 22/128 | 16/128 | 22/128 | 60/384 | 15.625% | Superseded |
| Stage 2: rejection SFT | 22/128 | 29/128 | 21/128 | 72/384 | 18.750% | Superseded |
| Stage 3: rejection SFT | 34/128 | 29/128 | 26/128 | 89/384 | 23.177% | Superseded by stage 7 |
| Stage 4: prefix curriculum | 31/128 | 24/128 | 27/128 | 82/384 | 21.354% | Not adopted |
| Stage 5: hard completion | 29/128 | 27/128 | 30/128 | 86/384 | 22.396% | Not adopted |
| Soup345 | 31/128 | 28/128 | 30/128 | 89/384 | 23.177% | Tie; not adopted |
| Stage 6: solver-canonical | 20/128 | 26/128 | 25/128 | 71/384 | 18.490% | Not adopted |
| Stage 7: preference-weighted SFT | 31/128 | 31/128 | 33/128 | 95/384 | 24.740% | Superseded by stage 8 |
| Stage 8: fresh preference iteration | 33/128 | 35/128 | 30/128 | 98/384 | 25.521% | Superseded by soup78, moonshot, and stage 9 |
| Soup78: stage7+stage8 average | 33/128 | 33/128 | 33/128 | 99/384 | 25.781% | Superseded by moonshot and stage 9 |
| Moonshot: stratified weighted SFT | 32/128 | 35/128 | 35/128 | 102/384 | 26.562% | Superseded by stage 9; published until stage 9 upload |
| Soup-moonshot: soup78+moonshot average | 30/128 | 33/128 | 33/128 | 96/384 | 25.000% | Not adopted |
| **Stage 9: completion-focused stratified SFT** | **39/128** | **36/128** | **38/128** | **113/384** | **29.427%** | **Adopted; merge/upload pending** |

The adoption rule for later candidates was strict: a candidate had to exceed the incumbent. Stage 7 had to exceed 89/384, stage 8 had to exceed stage 7's 95/384, soup78 had to exceed stage 8's 98/384, moonshot had to exceed soup78's 99/384, soup-moonshot had to exceed moonshot's 102/384, and stage 9 had to exceed moonshot's 102/384. A tie was not enough. This avoided replacing the submission for noise-level changes or a more stable but no better checkpoint.

## Stage-by-stage method

### Base model

The starting point was `google/gemma-4-26B-A4B-it` with no task-specific post-training. It solved 3, 2, and 1 puzzles on seeds 42, 43, and 44 respectively. The base result establishes that the format and planning problem are not already solved by the pretrained model.

### Stage 1: trajectory SFT

Stage 1 taught the task format and the basic program-synthesis behaviour. We generated 8,192 synthetic puzzles with gold step-by-step trajectories and trained a LoRA adapter with Halo SFT for 120 steps at learning rate `1e-4`, using LoRA EP2 on Modal H200:2, packing, and maximum length 512.

Performance rose to 60/384. This was the largest single jump and shows that explicit trajectory supervision can turn a near-zero base result into a usable policy. It did not yet prove recursive self-improvement: the teacher trajectories came from the generator.

### Stage 2: first verifier rejection-sampling round

Stage 1 sampled 1,024 fresh prompts, four candidates per prompt: one greedy candidate and three sampled candidates at temperature 0.7. The exact verifier kept the shortest solved trajectory for each prompt. It found 263 unique solved prompts from 4,096 generations.

Stage 2 training used each selected self-trajectory twice plus an equal amount of gold replay. Half of the replay covered sampled prompts the model had not solved; the rest was fresh same-distribution replay. The resulting 1,052 rows were trained for 24 steps at learning rate `5e-05` as a new LoRA on the merged stage 1 model.

Solved rate rose from 60/384 to 72/384. This was the first evidence that verifier-filtered self-generated data could improve the next generation under the same greedy held-out protocol.

### Stage 3: second rejection-sampling round

The loop was repeated from merged stage 2. Another 1,024 fresh prompts were sampled four times each. The verifier found 384 unique solved prompts, up from 263 in the previous round. Stage 3 again trained selected self-trajectories twice plus equal gold replay, for 1,536 rows, 24 steps, and learning rate `5e-05`.

Performance rose to 89/384. Two successive gains—60 to 72 to 89—support the rejection-sampling RSI loop for this task. They also show diminishing headroom: many remaining failures were not format errors, but incomplete plans that reached only part of the target set or exhausted the step budget.

### Stage 4: prefix curriculum

Stage 4 tested whether partial progress could teach completion. From merged stage 3, we sampled 1,024 prompts four times each. The verifier found 403 fully solved prompts and 532 additional prompts with a valid prefix reaching at least one target. Full solutions were weighted twice. Partial prefixes were truncated at the last target hit, rewritten as subproblems containing only the hit target subset, and weighted by the number of targets hit. Equal gold replay was added, producing 3,322 rows; training ran for 32 steps.

Stage 4 scored 82/384 and was not adopted. Diagnosis explains why: format failures fell from 54 to 15 and arithmetic mismatches from 14 to 8, but `too_many_steps` failures rose from 168 to 249. The model became cleaner and more willing to continue, yet worse at finishing all three targets within eight steps. Subset-target `DONE` examples appear to have diluted the full-task completion objective.

### Stage 5: hard full-completion replay

Stage 5 removed subset objectives and returned to full three-target completion. It reused the stage 4 candidate pool, kept only full solutions of at most six steps once, and added gold trajectories for unsolved prompts twice. Training branched from merged stage 3 for 24 steps.

Stage 5 scored 86/384, below stage 3, and was not adopted. It slightly reduced step-budget failures, but arithmetic mismatches increased and large-target performance fell. More hard gold replay did not by itself teach the missing planning behaviour.

### Soup345: checkpoint averaging

Soup345 equally averaged merged stage 3 with candidate merges of stages 4 and 5. Averaging was done globally by tensor key, following the stage 3 shard layout, after shard-boundary differences were detected and corrected.

Soup345 scored 89/384, exactly tying stage 3, with more even seed results. It improved format and valid-but-incomplete failures, but worsened `too_many_steps`. Because the adoption bar was strictly greater than 89, soup345 was not adopted. The tie is still useful evidence: averaging preserved capability and changed the failure mix, but did not expand the solved set overall.

### Stage 6: solver-canonical short paths

Stage 6 tested a deterministic teacher. A beam solver generated short solutions for 1,024 fresh synthetic prompts; solved rows were duplicated, and training branched from soup345 for 24 steps. The hypothesis was that canonical short paths would directly attack step inefficiency.

The result was 71/384, a clear failure. `too_many_steps` rose to 223, arithmetic mismatches rose to 33, and solved puzzles with maximum target above 1,000 fell from 22 under stage 3 to 10. Solver-optimal helpers were not necessarily model-learnable helpers. We killed pure solver imitation for this submission.

### Stage 7: preference-weighted SFT

Stage 7 returned to the model's own candidate distribution and used near misses as a signal about where extra reinforcement was needed. It branched from merged stage 3 and reused the stage 4 candidate file sampled from that checkpoint.

For each prompt:

- The shortest verifier-solved trajectory was the chosen example.
- If the same prompt also had a rejected near miss whose valid prefix reached at least two targets, the chosen trajectory was weighted four times.
- Otherwise, the chosen trajectory was weighted twice.
- Hard gold replay for unsolved prompts was weighted once and capped at the number of chosen prompts.
- Rejected near-miss trajectories were counted and explicitly excluded from SFT. A leakage check fails preparation if a rejected answer enters the training rows.

This is preference-weighted SFT, not DPO: there is no pairwise preference loss and rejected trajectories are not trained against directly. Training ran for 24 steps at learning rate `5e-05`.

Stage 7 scored 31/128, 31/128, and 33/128, for 95/384. It exceeded stage 3 by six puzzles and was adopted. The consistency across seeds is encouraging, although the margin is still small enough that more eval seeds would be valuable.

### Stage 8: fresh preference iteration

Stage 8 repeated the stage 7 principle from the adopted merged stage 7 checkpoint, but sampled fresh identity-disjoint prompts rather than reusing the stage 4 candidate pool. Sampling used 1,024 standard prompts with four candidates each (one greedy and three at temperature 0.7), excluding known train/eval and previously sampled identities. Preparation again weighted the shortest verifier-solved chosen trajectory x4 when the same prompt had a near miss reaching at least two targets, otherwise x2, with hard gold replay x1 capped at the chosen-prompt count and rejected near misses excluded. Training branched from merged stage 7 for 24 steps at learning rate `5e-05`.

Stage 8 scored 33/128, 35/128, and 30/128, for 98/384. It exceeded stage 7 by three puzzles and was adopted under the pre-registered >95/384 bar. The margin is small, so this is evidence that another fresh preference iteration did not collapse and produced a modest gain, not proof of a large capability jump.

### Soup78 and compressed moonshot

Soup78 equally averaged merged stages 7 and 8 and scored 33/128 on every seed, for 99/384. It recovered large-target solving from 20 to 24 while retaining most of stage 8's completion gains.

The compressed moonshot then sampled 2,048 fresh identity-disjoint prompts from soup78, stratified approximately 20/40/40 by small, medium, and large maximum target, with four candidates per prompt. Only verifier-solved chosen trajectories of at most seven steps were kept. Same-prompt near misses reaching at least two targets received magnitude weights small x1, medium x2, and large x3, multiplied by a step factor of x2 for at most six steps or x1 for seven steps and capped at six repeats. Non-pair chosen trajectories and capped unsolved gold replay were x1; rejected near misses were excluded. Training branched from soup78 for 48 steps at learning rate `5e-05`.

Moonshot scored 32/128, 35/128, and 35/128, for 102/384, exceeding soup78 under the >99/384 bar. It did not reach the >120/384 target. Diagnosis versus soup78 showed `too_many_steps` falling 197 to 174, format failures 38 to 36, medium-target solving rising 48 to 52, and large-target solving rising 24 to 26, while small-target solving fell 27 to 24 and valid-but-incomplete programs rose 30 to 54. Unsolved puzzles hitting two of three targets rose 100 to 116, and paired churn was moonshot-only 23 versus soup78-only 20. The intervention improved step efficiency and larger targets but traded away completion discipline; it was a modest gain, not the intended jump.

A final equal-weight soup-moonshot average of soup78 and moonshot scored 30/128, 33/128, and 33/128, for 96/384, and was rejected under the >102/384 bar. Diagnosis versus moonshot showed valid-but-incomplete programs improving 54 to 41, but `too_many_steps` worsening 174 to 188; paired churn was moonshot-only 17 versus soup-moonshot-only 11. Averaging diluted moonshot's step-efficiency gain more than it recovered completion.

### Stage 9: completion-focused stratified iteration

Stage 9 branched from merged moonshot to target its completion trade-off. It sampled 2,048 fresh identity-disjoint prompts stratified 410/819/819 by small, medium, and large maximum target, with four candidates per prompt. Unlike moonshot's seven-step cap, the shortest verifier-solved chosen trajectory could use at most eight steps. Same-prompt near misses reaching at least two targets received magnitude weights small x1, medium x2, and large x3, multiplied by a step factor of x2 for at most seven steps or x1 for eight steps and capped at six repeats. Non-pair chosen trajectories and capped unsolved gold replay were x1; rejected near misses were excluded. Training ran for 48 steps at learning rate `5e-05` with LoRA r64 attention-only.

Stage 9 scored 39/128, 36/128, and 38/128, for 113/384, exceeding moonshot under the >102/384 bar and becoming the adopted checkpoint; merge and Hugging Face upload are pending. Diagnosis versus moonshot showed valid-but-incomplete programs falling 54 to 36, format failures 36 to 26, and solved counts by maximum target rising from 24/52/26 to 27/56/30 for small/medium/large, while `too_many_steps` rose 174 to 185 and arithmetic mismatches rose 14 to 21. Unsolved puzzles hitting two of three targets fell 116 to 98, early DONE fell 13 to 9, and paired churn was stage9-only 23 versus moonshot-only 12. Relaxing the chosen-step cap recovered completion without giving back the solved-count gains.

## Failure diagnosis

Diagnosis of stage 3's 295 unsolved eval puzzles showed:

- 168 `too_many_steps` failures.
- 55 valid-but-incomplete programs.
- 54 format failures.
- 14 arithmetic mismatches.
- 103 unsolved puzzles reached two of three targets.
- 210 unsolved puzzles used all eight valid steps.

The main bottleneck was therefore hidden-helper planning and completion under the step budget, not arithmetic alone. The model often found a route to part of the target set but failed to choose shared intermediates early enough to finish.

Later candidates separated the failure modes:

- Stage 4 improved format and arithmetic but badly worsened step efficiency.
- Stage 5 slightly improved step efficiency but worsened arithmetic and large-target solving.
- Soup345 improved format and incomplete-program failures but worsened step-budget failures.
- Stage 6 worsened both completion and arithmetic, showing that solver paths were off-distribution for the model.
- Stages 7 and 8 suggest that reinforcing model-reachable solved routes at near-miss boundaries is more effective than either subset curricula or solver imitation.
- Soup78 combined complementary stage 7/8 wins. Moonshot reduced step-budget failures and improved medium/large targets, but increased valid-but-incomplete failures, showing that step efficiency and completion discipline remain competing objectives. Soup-moonshot partially reversed that trade-off and fell to 96/384, so it was not adopted. Stage 9 then recovered completion (valid-but-incomplete 54 to 36) by allowing eight-step chosen trajectories, at some cost in step-budget and arithmetic failures, and reached 113/384.

## Platforms used

Modal was used for the GPU and CPU work:

- LoRA EP2 training on H200:2.
- Rejection sampling, prefix sampling, and evaluation on one H200.
- Checkpoint merging, diagnosis, data preparation, and Hugging Face upload on CPU.
- Stage 1 training runtime was 658.6 seconds.

Halo provided the training framework and Gemma 4 LoRA recipe path. The synthetic generator, verifier, sampling selection, diagnosis, and stage-specific data preparation are in this repository.

## Reproducibility and artifacts

Training and evaluation commands are documented in `MODAL.md`. The standalone evaluation command is:

```bash
python competition/santa_rsi/eval.py --model <model> --seed <seed> --eval-n 128
```

Artifacts and links:

- Base model: `google/gemma-4-26B-A4B-it`
- Model repository: https://huggingface.co/raylao/gemma4-santa-synthetic-rsi
- Dataset repository: https://huggingface.co/datasets/raylao/santa-synthetic-register-trajectories
- Writeup: https://huggingface.co/spaces/raylao/gemma4-santa-synthetic-rsi-writeup
- X post: https://x.com/LaoRay4/status/2131027352218128619

Publication status: stage 9 is adopted at 113/384; merge-stage9 and the Hugging Face upload of merged-stage9 are pending. Moonshot remains the published checkpoint at 102/384 as merged-moonshot (private: false) until that upload completes; soup-moonshot was rejected at 96/384.

## Data boundary and safety

All puzzles are synthetic and generated by code in this repository. No Santa scored or practice puzzles, sample-submission data, frontier programs, or other participant code were used. Training, sampling, and evaluation identities are disjoint by exact starts-plus-targets identity.

The verifier is deterministic and local to the task. It does not execute arbitrary code; it parses a restricted register-program grammar and recomputes integer arithmetic. This makes the training signal auditable and avoids rewarding malformed or unsafe outputs.

## Limitations

- This is a synthetic micro-puzzle distribution: three starts, three targets, values capped by the generator, and an eight-step answer limit. It is far smaller than real Santa puzzles.
- Exact-match rate was 0. The model learned to find verifier-valid alternatives, not to reproduce gold programs.
- The final margin over moonshot is eleven puzzles out of 384, and the >120/384 target was not reached. More seeds and fresh eval sets would strengthen the claim.
- There is no hard-curriculum stratified eval in the headline result, so hard-puzzle improvement is unproven.
- There is no general regression benchmark in this writeup; improvement on this task should not be read as general reasoning improvement.
- Rejection sampling can bias training toward prompts the model already solves. Replay and near-miss weighting mitigate that bias but do not eliminate it.
- Stages 7, 8, moonshot, and stage 9 are preference-weighted SFT, not DPO or online RL. Rejected examples influence weighting and exclusion, not a pairwise loss.

## Future work

The most informative next steps would be:

1. Evaluate stage 9 on more seeds and a stratified hard set with more starts, targets, larger values, and longer gold programs.
2. Add remaining-target state to the trajectory format and test whether explicit state tracking improves completion without turning eval into harness-assisted search.
3. Compare preference-weighted SFT with true DPO or another pairwise objective using the same chosen/rejected candidate pool.
4. Measure diversity collapse across rejection generations and add a saturation or diversity gate before another loop.
5. Test transfer to a second exact-verifier task family while changing only the task adapter, generator, and verifier.
6. Study which helper values the model chooses, not only whether it solves, to separate planning failure from arithmetic and stopping failure.

## Conclusion

The strongest result is not simply that stage 9 reached 113/384. It is the pattern across stages: trajectory SFT created the capability, two verifier rejection-sampling generations improved it, several plausible curricula failed for diagnosable reasons, near-miss-aware preference-weighted iterations and checkpoint averaging produced soup78, stratified magnitude/step weighting produced moonshot, and a completion-focused iteration from moonshot produced the best checkpoint without reaching the >120/384 target. That is a compact, measurable example of verifier-guided RSI post-training—and a reminder that the quality of the feedback loop matters as much as the quantity of generated data.
