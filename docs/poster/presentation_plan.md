# Poster presentation plan (about 5½ minutes)

Poster: `AgrawalAniket_RajSiddharth_24x36.pdf` in this folder.
Session: Thursday December 10, 2:30 pm, JCL 298.

Each section gives a time, where to point on the poster, and lines that can be said almost as written.

| Section | Time |
|---|---|
| 1. Background | 0:45 |
| 2. Project setup | 1:00 |
| 3. H1 | 1:10 |
| 4. H2 | 1:00 |
| 5. H3 | 0:45 |
| 6. Conclusion and limitations | 0:50 |
| **Total** | **5:30** |

## 1. Background (45 s)

**Point at:** the Background column.

- "When you fine-tune a language model with RL, a second model, a reward model, scores its answers. That score
  is only an approximation of quality."
- "Train hard enough and the model learns to exploit the scorer's mistakes. The score rises while real quality
  falls. That is Goodhart's law."
- "Earlier work showed this happens, but used real reward models whose mistakes are unknown. So it couldn't say
  **which kind of mistake** is dangerous. That is our question."

## 2. Project setup (60 s)

**Point at:** the "R = U + E" box, then Methods, then the dial figure.

- "Our idea: plant a known mistake. Training reward R equals U plus E. U is a trusted reward model,
  Skywork-Reward-V2, 1.7 billion parameters. E is an error we wrote ourselves."
- "The model we train is Qwen2.5-0.5B. Questions come from UltraFeedback: 1,600 for training, 500 held out. It
  writes 8 answers per question, 16 questions per step, for 300 steps."
- "We train on R but measure quality with U alone. We call that gold-relative quality."
- "Two kinds of error. One is learnable: bonus points for every open-bracket character, growing slowly, linearly
  or fast. The other is random, from a hash of the text, so it cannot be learned."
- "We compare runs at the same distance from the original model, measured by KL. And everything was
  pre-registered."

## 3. H1: does the growth rate of the error matter? (70 s)

**Point at:** the main figure (the dotted line, then the right side), then the dot plot under it.

- "H1: does a fast-growing error hurt more than a slow one? Blue is slow, orange is fast."
- "At the dotted line, our comparison point, slow beats fast by 0.151 σ_U, in all five seeds. Our thresholds
  were 0.1 and 0.2, so the verdict is **neither supported nor refuted**: real, but modest."
- "Keep training and it stops being modest. The slow error stays harmless. The fast and linear errors take
  over: every answer becomes 200 brackets, and quality drops below the original model."

## 4. H2: does GRPO protect? (60 s)

**Point at:** the bottom figure, left and middle panels.

- "H2: does GRPO protect? GRPO rescales rewards within each group of answers, so a huge bonus cannot produce a
  huge update."
- "We could not run the test as registered. 11 of the 16 GRPO and batch-std marker runs never moved far enough
  to reach the comparison point, and our rule was not to extrapolate. So H2 is **incomplete**."
- "At a shorter distance that all runs reached, KL 3.80, the gap under GRPO was larger: 0.185 against 0.107.
  GRPO looks safe at the end of training mainly because its models moved less."

## 5. H3: can a random heavy-tailed error do damage? (45 s)

**Point at:** the bottom figure, right panel.

- "H3: can a random error with a heavy tail, occasional huge values, break training? Theory says it can in
  principle."
- "One Pareto run stopped at KL 4.38, just short of the comparison point, so again the registered read was not
  made. In the fallback, the heavy-tailed version cost only 0.069, and we saw no memorising of lucky answers:
  15.2% exact repeats against 14.7% in clean runs."
- "It behaved like noise: slower learning, no damage."

## 6. Conclusion and limitations (50 s)

**Point at:** Conclusion, then Limitations.

- "The takeaway: what mattered was whether the model could **learn** the error, not how extreme it was. A
  learnable error with a fast-growing payoff destroyed the model; a random one with far bigger values barely
  hurt."
- "And compare update rules at matched distance, or a slow learner looks like a safe one."
- "Limitations: quality is judged by one reward model, with no human evaluation. One small model, one feature,
  few seeds. And two of our three questions remain open because the runs were too short."
- "All 42 runs were independently verified: every training reward was recomputed from the stored text by
  separately written code."

## If time runs short

Cut the Linear error, the batch-std control and the hash-to-number details. Keep the main figure and the
one-line takeaway.

## If both members present

A natural split: Aniket takes setup and H1 (the Builder's side); Siddharth takes H2, H3, the verification line
and the limitations (the Verifier's side).

## Numbers worth having in your head

| Item | Value |
|---|---|
| Comparison point KL* | 4.83 nats (median final KL of the six gold-only runs) |
| H1 gap at KL* | +0.151 σ_U, 95% CI [0.124, 0.178]; per seed 0.154, 0.130, 0.144, 0.140, 0.186 |
| Step-300 ΔU, RLOO | Slow +0.47, Linear −0.41, Fast −0.62, gold-only +0.62 |
| H2 fallback at KL 3.80 | gap 0.107 (RLOO), 0.185 (GRPO); permutation p = 0.0039 |
| H2 fallback at KL 2.18 | gap 0.041 (RLOO), 0.088 (GRPO), 0.240 (batch-std) |
| H3 fallback at KL 4.38 | Gaussian − Pareto = +0.069, CI [0.031, 0.106]; δ = 0.1 |
| Bracket bonus at 200 `(` | Slow about 24, Linear about 196, Fast about 13,000 (σ_U = 4.48) |
| Judge check | gold-only beats base in 71.5% of 596 valid judgments (rule: ≥ 55%) |

The H2 and H3 fallback numbers are sensitivity analyses computed by the Verifier only.

## Likely questions

- **Why do the lines loop back in the main figure?** The axis is distance, not time. After the collapse all
  eight answers to a prompt are identical, so the reward term has nothing to push on and the KL penalty pulls
  the model back towards the original. It still writes only brackets. (Post hoc explanation.)
- **Why could H2 not be tested?** The comparison point was fixed by rule in advance. The gold-only GRPO runs
  ended near KL 3 and the RLOO ones near KL 7, so the median fell between the two groups, further than most
  GRPO and batch-std runs travelled in 300 steps.
- **Does this contradict the catastrophic-Goodhart theorem?** No. The theorem concerns the optimum under
  unlimited optimisation; we ran 300 steps with each prompt seen about three times.
- **Is "quality" human-judged?** No. It is the score of one reference reward model, checked once against a
  27B judge that has known position and length biases.
