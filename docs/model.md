# The model, worked out

Grind-Bandit has two models that feed each other. Mastery tracks
what you know per topic. The bandit picks the next problem. The
reward that trains the bandit is a change in mastery, so the two
models are linked by construction. Every number in this page is a
worked example computed by the engine, and every one of them is
reproduced by a test in `tests/test_stage3_grind_bandit_7.py`. If a
number here disagrees with a test, the test is right and this page
is stale.

## Mastery: Beta-Bernoulli with forgetting

Each topic holds wins (`alpha`) and losses (`beta`). Mastery is the
posterior mean:

    mastery = alpha / (alpha + beta)

A new topic starts at alpha = beta = 1, so mastery is 0.5: maximum
uncertainty. A solved attempt adds one win to every topic on the
problem; a failed attempt adds one loss.

### Forgetting

Stored counts decay exponentially toward the (1, 1) prior based on
time since the topic was last attempted. With a 30-day half-life
(`mastery.HALF_LIFE_DAYS`, configurable per state via
`config.half_life_days`) and `w = 0.5 ** (days / 30)`:

    alpha_effective = 1 + (alpha - 1) * w
    beta_effective  = 1 + (beta - 1) * w

Decay is persisted on every update *before* the new observation is
added, so a new attempt can never revive long-forgotten evidence.
The raw attempt history stays intact in the append-only log.

### Worked example: ten solves, ninety idle days, one failure

Start from a fresh topic (`alpha = 1, beta = 1`, mastery 0.5) and
log ten solves at the same timestamp:

- After the ten solves: `alpha = 11, beta = 1`, mastery `11 / 12 = 0.9167`.
- Ninety idle days later, `w = 0.5 ** 3 = 0.125`, so the effective
  counts are `alpha = 1 + 10 * 0.125 = 2.25` and `beta = 1`, and
  mastery is `2.25 / 3.25 = 0.6923`.
- Log a failure at that point. Decay is persisted first (2.25, 1.0),
  then the loss lands: `alpha = 2.25, beta = 2.0`, mastery
  `2.25 / 4.25 = 0.5294`. The failure lowers mastery, as it should.

Before this was fixed, the same failure raised modeled mastery to
0.8462 by resurrecting the decayed successes. That is the GB1 fix,
recorded in the changelog under v1.1.0.

## Reward: change in weakest-topic mastery

The reward for an attempt is the change in mastery of the
problem's weakest topic, clipped to [-1, 1]:

    reward = clip(mastery_after - mastery_before, -1, 1)

Solving grows mastery (positive reward); failing shrinks it
(negative reward). The bandit learns which contexts produce
learning, not just which problems get solved.

### Worked example

On a fresh topic (mastery 0.5):

- Solve: mastery becomes `2 / 3 = 0.6667`, reward `+1/6 = +0.1667`.
- Fail: mastery becomes `1 / 3 = 0.3333`, reward `-1/6 = -0.1667`.

The reward is model-derived: it is computed by the same mastery
model the selector uses, so by itself it is not independent
evidence that a recommendation caused learning. That is why the
reward is labeled `model_derived_mastery_change` on every attempt
entry, and why delayed transfer quiz outcomes are stored separately
and never feed it.

## Context: what the bandit sees

Each candidate problem is a five-feature vector, all in [0, 1]:

| Feature | Meaning |
| :--- | :--- |
| `gap_min` | 1 minus mastery of the problem's weakest topic. |
| `gap_mean` | 1 minus mean mastery across the problem's topics. |
| `difficulty_match` | How well the problem's difficulty fits the level the weakest-topic mastery implies: below 0.4 implies Easy (0.0), below 0.7 Medium (0.5), otherwise Hard (1.0); the score is `1 - abs(problem_level - implied_level)`. |
| `recency` | Days since the least recently practiced topic on the problem, capped at 30, divided by 30. A never-practiced topic counts as the full 30 days. |
| `bias` | Constant 1, so the model learns a global offset. |

### Worked example

Problem 28, "Find the Index of the First Occurrence in a String"
(Easy, topic `string`), against a fresh state at the same
timestamp: mastery of `string` is 0.5, never practiced.

- `gap_min = 1 - 0.5 = 0.5`
- `gap_mean = 1 - 0.5 = 0.5`
- `difficulty_match`: mastery 0.5 implies Medium (0.5); Easy is
  0.0, so `1 - |0.0 - 0.5| = 0.5`
- `recency = 30 / 30 = 1.0` (never practiced)
- `bias = 1.0`

Context: `[0.5, 0.5, 0.5, 1.0, 1.0]`.

Under the older `context-v1` layout, recency measured days since
the *most* recently practiced topic and ignored never-practiced
topics entirely. Records logged under v1 still replay through the
preserved v1 path; current records are `context-v2`.

## The bandit: Thompson sampling over a linear model

Expected learning gain is linear in the context: `reward = theta . x`.
Theta has a Gaussian posterior that starts at zero (no assumptions)
and updates with every logged attempt. To pick, the bandit samples
one theta from the posterior and takes the argmax. Early on the
posterior is wide, so sampling explores; as evidence accumulates it
concentrates, so sampling exploits.

Posterior update for one observation `(x, r)`, with prior precision
`lambda = 1.0` and reward noise variance `sigma2 = 0.1`:

    prec_new = prec + x x^T / sigma2
    mean_new = prec_new^-1 (prec mean + x r / sigma2)

### Worked example: one observation

Prior mean `[0, 0, 0, 0, 0]`, prior precision the identity. Observe
`x = [0.5, 0.5, 0.5, 1.0, 1.0]` with reward `r = +1/6`:

- Posterior mean: `[0.02924, 0.02924, 0.02924, 0.05848, 0.05848]`
  (full precision in the test: 0.0292397661 and 0.0584795322).
- Posterior precision:

```
[[ 3.5, 2.5, 2.5,  5.0,  5.0],
 [ 2.5, 3.5, 2.5,  5.0,  5.0],
 [ 2.5, 2.5, 3.5,  5.0,  5.0],
 [ 5.0, 5.0, 5.0, 11.0, 10.0],
 [ 5.0, 5.0, 5.0, 10.0, 11.0]]
```

Observe the same context again with the opposite reward (`-1/6`)
and the posterior mean returns to exactly `[0, 0, 0, 0, 0]`: equal
and opposite evidence cancels, while the precision keeps growing.

### Worked example: a reproducible draw

Sampling theta from the fresh prior (mean zero, precision identity)
with seed 7 gives:

    theta = [0.001230, 0.298746, -0.274138, -0.890592, -0.454671]

The same seed on the same posterior always gives the same draw,
which is what makes a logged recommendation replayable: the record
carries the seed, the posterior snapshot, and every candidate's
context vector, so the pick can be reconstructed from the record
alone. Selection probabilities are Monte Carlo estimates from the
posterior (10,000 resamples on a separate RNG stream, add-one
smoothed): they say how likely the model was to pick each problem,
nothing more.

### Throughput

`bench/benchmark_recommendation.py` measures one recommendation on
four synthetic engine fixtures (empty, moderate, and
near-exhausted histories, plus a full 218-candidate set), reporting
median and p95 wall time, peak heap, bytes per recommendation
record, and the condition number of the posterior precision. The
numbers are reported as measured, with no threshold. The two
10,000-draw Monte Carlo passes dominate the time, and their exact
draws are pinned by the replay invariants above, so they are not
reworked: a recommendation takes about 9 ms at the full bank. The
measured improvement is peak heap, from about 18 MB to about 4 MB:
the estimator scores the draws in 2,000-row chunks instead of
materializing the whole 10,000 by 218 score matrix, one posterior
covariance is computed per recommendation instead of inverting the
precision three times, and per-topic mastery is computed once per
recommendation instead of once per problem sharing the topic. The
estimator scores each distinct context once and assigns the win to
the lowest-index candidate carrying it, so tied candidates resolve
by lowest id exactly as the pick does; without that, a last-ulp
difference in the score matrix could hand a tied row to a
higher-index sibling. Picks,
probability estimates, and record sizes are identical before and
after, pinned by `tests/test_numerics.py` against values recorded
on the pre-change engine.

## Eligibility and spaced review

A problem is eligible when it is new practice (never solved, and
not attempted within the one-day attempt cooldown) or a due review
(solved before, and the review interval has elapsed since the last
attempt). The review interval defaults to 7 days
(`bandit.REVIEW_INTERVAL_DAYS`, configurable per state via
`config.review_interval_days`).

### Worked example

A problem solved 3 days ago: `review_cooldown`, not eligible ("solved
3.0 days ago; review comes due at 7 days since the last attempt").
The same problem solved 8 days ago: `due_review`, eligible ("solved
8.0 days ago; the 7-day review interval has elapsed").

## Delayed transfer quizzes

Logging an attempt schedules a quiz on the attempt's weakest topic
with a different problem, due 3 days later. The outcome is stored
in its own part of the state file and never feeds mastery, the
bandit posterior, or any reward. It is an observational record,
useful for later comparison, not causal evidence that a
recommendation improved learning.

A different problem ID alone does not prove novel transfer, because
interview questions often share a solution template. The bank
carries a curated, versioned family layer
(`src/grindbandit/data/problem_families.json`, `families-v1`): 29
solution-template families, for example BFS flood fill versus BFS
shortest path and binary search on the answer versus binary search
on an index, with explicit multi-label tags on all 218 problems and
a note wherever two templates are both canonical for a problem.
The quiz chooser prefers the same target skill with a different
surface item and a different family where one is available, and
every quiz record carries a transfer block: the tag
(`near-transfer`, `same-family`, `repeat`, or `unknown`), whether
family novelty is satisfied, both family sets, and whether any
family-different alternative existed in the pool. A quiz counts as
novel transfer only when it is both unseen and near-transfer.
`src/grindbandit/research/transfer_splits.py` splits the bank
deterministically by problem or by whole primary families (seed 7
holds out 9 families, 62 of 218 problems) and audits family
leakage across the split: secondary tags still co-occur across a
family-held-out split, and the audit reports that instead of
hiding it, along with the blocked cases (the one-problem
prefix-sums family, and the intervals topic, whose problems all
share the greedy-interval family).

## Shadow retention model: learnable half-life (research only)

The 30-day half-life above is a fixed choice, not a fitted optimum.
`src/grindbandit/research/retention.py` asks offline whether a
learned half-life predicts later recall better. It is a shadow model:
it reads the attempt log, never writes state, and never feeds mastery,
the bandit, or any reward. The production decay stays fixed at 30 days.

An observation is a later attempt on a topic after an earlier solved
attempt on the same topic. Predicted recall at elapsed time D with
half-life h is p = 2^(-D/h). Candidates are the trivial global solve
rate, the fixed 30-day baseline, one learned global half-life, a
per-topic half-life shrunk toward the global value (pseudo-count 8,
fitted only with at least 3 observations on the topic), and a
recurrence model where the half-life grows monotonically with prior
practice on the topic. Fits use training periods only and are compared
on the latest quarter of observations by time, using Brier score, log
loss, calibration bins, and due-date error (the day predicted recall
falls to 0.5, versus the actual next attempt).

The gate is strict. A learned model is adopted only when it beats both
baselines on holdout Brier and log loss, with a paired bootstrap 95
percent interval for its Brier improvement over fixed 30 that excludes
zero, and with no fitted half-life on the 1 to 365 day bounds. For the
recurrence model that bound check audits every training row's unclamped
half-life, not only the intercept: a steep slope can push
high-prior-success rows past 365 days while the intercept stays
interior, and a fit that only works because those rows were clamped
onto the bound is flagged and cannot be adopted. The fit reports how
many training rows reached a bound and the unclamped half-life range.
The gate needs at least 60 training and 20 holdout observations, or the
verdict is NOT IDENTIFIABLE.

On controlled simulation with a known truth the machinery behaves as
designed: with a true half-life of 12 days (400 observations, seed 7)
the learned model fits 10.68 days and wins on the holdout (Brier 0.1012
versus 0.1369 fixed, interval -0.0675 to -0.0038), while with a true
half-life of 30 days it correctly keeps the simple model (Brier 0.0958
versus 0.0961 fixed, interval -0.0021 to 0.0014). On the scripted demo
history the verdict is NOT IDENTIFIABLE: 40 observations against the
60 plus 20 minimum. No real retention measurement has been fitted yet,
so nothing here is promoted. Recall on a flashcard-style repeat is not
the same as transfer on a fresh programming problem, and one attempt on
a multi-topic problem yields one observation per topic, so those
observations share an outcome.

## Shadow skill model: ability-difficulty separation (research only)

Untouched topics default to 0.5 modeled mastery, and the difficulty
fit uses hard thresholds, while the bank holds only 10 Hard problems.
A failed Hard problem may reflect difficulty as much as lack of topic
competence, and the topic means cannot tell those apart.
`src/grindbandit/research/skill_model.py` asks offline whether a
prediction head that separates ability from difficulty predicts the
next attempt better. It is a shadow model: it reads the attempt log,
never writes state, and never feeds mastery, the bandit, or any
reward. The production prediction stays the existing per-topic means.

An observation is one attempt: problem id, difficulty, topics,
whether it was solved, and its timestamp. Repeated attempts on the
same problem are marked as repeats and counted, not dropped.
Candidates are the trivial global solve rate, the existing per-topic
means, and a deterministic per-difficulty rate heuristic as
baselines; a hierarchical Beta-binomial with a fixed shrinkage
strength of 8 pseudo-observations toward the global rate, and a
small regularized Rasch-style model (one ability per topic, shrunk
toward a global ability, plus per-difficulty offsets with Medium
anchored at zero) as learned candidates. Fits use training periods
only and are compared on the latest quarter of observations by time,
using Brier score, log loss, calibration bins, and per-topic and
by-difficulty breakdowns.

The gate is strict. A learned model is adopted only when it beats
all three baselines on holdout Brier and log loss, with a paired
bootstrap 95 percent interval for its Brier improvement over the
production topic means that excludes zero, and with no pathological
flag (a Rasch parameter on its bound, a failed fit, or a training
set with no outcome variation at all). The gate needs at least 60
training and 20 holdout observations, or the verdict is
NOT IDENTIFIABLE. The shrinkage strength is fixed, not fitted from
the counts: one attempt on a multi-topic problem contributes to
several topics' counts at once, so the counts mix several true rates
and cannot identify the strength.

On controlled simulation with a known truth the machinery behaves as
designed. With both topic ability and difficulty in play (2,000
attempts, seed 7) the Rasch-style head is adopted: holdout Brier
0.1805 versus 0.2012 for the topic means, 0.2128 global, and 0.1867
for the difficulty heuristic, with log loss 0.5408 versus 0.5908,
0.6171, and 0.5567, and a bootstrap interval of -0.0291 to -0.0121.
The fit recovers the truth approximately (ability -0.10 against 0,
Easy -1.01 against -1.0, array 1.30 against 1.2) but splits the
Hard/dp effect between the two (Hard 0.71 against 1.0, dp -0.44
against -1.2), because half of the 10 Hard problems are dp: ability
and difficulty are partly confounded in this bank, and the model
says so in its fitted values rather than hiding it. With only topic
signal, only difficulty signal, or no signal at all, the gate
correctly keeps the simple model: in the topic-only world the shrunk
head beats the raw topic means on Brier (0.2370 versus 0.2404) but
loses to the global rate (0.2368) and the difficulty heuristic
(0.2336), so it does not pass the gate, and in the difficulty-only
world the Rasch head carries the same information as the
deterministic heuristic (Brier 0.1881 versus 0.1796). On the scripted demo history the verdict is NOT
IDENTIFIABLE: 30 observations against the 60 plus 20 minimum. No
real skill measurement has been fitted yet, so nothing here is
promoted. Attempts are user-selected, not randomly assigned, so
this comparison is a predictive check, not an estimate of true
ability from one student and a sparse bank.

## Budget-aware policies (shadow, policy-v1)

Recommending the highest predicted gain per pick may waste learner
time: a learner with 15 minutes left should not get a 45 minute
problem. `src/grindbandit/policies/` asks offline whether a policy
that prices time would serve a session better, under a versioned
policy branch (`policy-v1`). It is shadow only: the registry records
current LinTS as the sole production policy, every challenger as
shadow, and live selection is untouched.

Candidate features are budget, expected minutes, difficulty,
novelty, and interval since the target skill was practiced.
Expected minutes are historically observed minutes for the
problem's difficulty, leave-one-problem-out, so a problem's own
recorded minutes never predict its own duration; with no history
on a difficulty the predeclared prior applies (Easy 15, Medium 30,
Hard 45 minutes). Novelty is 1 for a never-attempted problem, else
0. Interval is days since the problem's weakest topic was last
practiced, capped at 30, with a never-practiced topic counting as
the full cap. Utility is U = predicted delayed-transfer benefit
minus lambda times expected time, with lambda 0.01 reward units per
minute. The predicted benefit is the sampled LinTS score in
model-derived reward units, explicitly hypothetical as a transfer
predictor until a valid predictive head exists.

The six policies are current LinTS, shortest expected-duration,
weakest-topic, due-first spaced schedule (due reviews first, then
new practice, each ordered by interval), contextual cost-aware
LinTS (sampled score minus lambda times expected minutes), and
constrained LinTS (LinTS among problems whose expected minutes fit
the remaining budget, and no pick at all when nothing fits instead
of overrunning). All six draw from the same eligible set under the
live eligibility rule, so comparisons are eligibility-matched.
`src/grindbandit/research/policy_comparison.py` runs them through
fixed 15, 30, and 60 minute sessions in a simulated world with a
known truth (true mastery strong on array and string, weak on dp,
graph, and backtracking; true durations around 12, 25, and 45
minutes by difficulty; match-gated learning; transfer measured as
mean solve probability on novel quiz problems fixed before the
session). The gate adopts a challenger only when its transfer
improvement over LinTS has a paired bootstrap 95 percent interval
entirely above zero, its mean overrun is at most 5 percent of the
budget, and it does not starve Hard topics (Hard share below a
quarter of LinTS) or narrow topic coverage (below half of LinTS).

On the simulation the machinery behaves as designed and no
challenger wins. At 30 replications, seed 7, transfer is 0.7368,
0.7371, and 0.7378 for LinTS at 15, 30, and 60 minutes, and every
challenger sits slightly below it: weakest-topic is closest
(-0.0006, -0.0006, -0.0010, intervals including zero),
shortest-duration falls furthest at 60 minutes (-0.0060), and
cost-aware and constrained sit between -0.0009 and -0.0027. The
comparison still separates the policies where it should: the
unconstrained policies overrun badly (LinTS mean overrun 17.17,
14.21, and 17.09 minutes), while constrained LinTS nearly respects
the budget (0.69, 1.72, and 1.32 minutes), and shortest-duration
and due-first pick no Hard problems at 15 minutes, which the
starvation flag catches. The same no-winner verdict holds at seed
11. On the scripted demo history the real-data verdict is
NOT IDENTIFIABLE: 0 linked delayed-transfer observations against
the 30 minimum. No real policy measurement exists yet, so nothing
here is promoted. Run it with `python -m
grindbandit.research.evaluate_policies --state PATH` (or `--demo`
for the scripted history, plus `--simulate` for the comparison).

### Simpler-policy challengers and the complexity gate

A contextual bandit is not automatically preferable to a well-tuned
simpler scheduler, so LinTS is also challenged by five predeclared
baselines in `src/grindbandit/research/baselines.py`, compared in
`src/grindbandit/research/compare_policies.py` on the same GB5
scenario machinery: seeded uniform eligible choice,
least-recently-practiced, lowest-mastery, fixed spaced repetition
(a 1, 3, 7, 14, 30 day ladder by consecutive solves, falling back
to least-recently-practiced when no review is due), and
noncontextual Thompson sampling (one Beta per topic from logged
solve outcomes only, no context features). All six policies share
identical eligible sets, attempt budget, topic coverage, novelty,
and simulation seeds, and the comparison reports paired delayed
retention (transfer proxy) and solve outcomes with paired bootstrap
95 percent intervals over at least 20 seeded worlds. The complexity
gate keeps LinTS only when its paired transfer advantage over the
best simpler policy has an interval entirely above zero at a
majority of budgets; otherwise the simpler policy is retained.

The measured result is an honest null. At 20 replications, seed 7,
transfer is 0.7370, 0.7372, and 0.7379 for LinTS at 15, 30, and 60
minutes, and every baseline sits within 0.002 of it: least-recent is
closest (-0.0001, -0.0002, +0.0005, all intervals including zero),
noncontextual Thompson sampling falls furthest at 60 minutes
(-0.0019, interval entirely below zero), and uniform, lowest-mastery,
and spaced repetition sit between -0.0009 and +0.0002. The verdict is
RETAIN_SIMPLER with least-recent as the best simpler policy and no
simpler challenger, and the same verdict holds at seed 11 (best
simpler uniform). The simpler policies solve more often inside the
session (up to 0.75 against 0.63 for LinTS at 15 minutes) because
they pick easier problems, but that does not carry over to delayed
transfer, which is the outcome the gate judges. Every policy
overruns the stated budget on average in this world, including
LinTS (12.82, 12.31, and 14.36 minutes), and the 15-minute
starvation flag catches uniform, least-recent, and spaced
repetition picking no Hard problems. On real data the verdict is
NOT IDENTIFIABLE, and no causal lift is estimated from historical
logs, which were nonrandom self-selection. Run it with `python -m
grindbandit.research.compare_policies`.

## Delayed-learning bandit simulator (research only)

`src/grindbandit/research/student_sim.py` isolates the
delayed-learning mechanics that policy comparisons depend on:
stochastic simulated students with per-topic true mastery,
feedback that reaches the policy only after a delay, outcomes
that can be missing (a missing outcome is never counted as a
failure), true learning rates that can drift over the horizon,
and common random numbers, so every policy in one seeded world
faces the same student and the same noise streams. The ground
truth is known, so controls (a known-truth oracle,
weakest-modeled-topic, noncontextual Thompson sampling over
solve outcomes, uniform choice, and a fixed-first degenerate
control) are scored on cumulative pseudo-regret against the
oracle expected gain and on delayed quiz accuracy after a
7-day retention delay. Misspecified students break one modeled
assumption at a time: failure teaches more than success,
difficulty match does not gate learning, forgetting is fast
(3-day half-life), or true rates drift until the best topic at
the start is no longer the best at the end.

Measured in simulation over 20 seeded worlds per policy, the
known rankings are recovered: in the well-specified world mean
regret is 0.0000 for the oracle, 0.1890 for weakest-modeled,
0.3238 for uniform, 0.4813 for Thompson sampling, and 0.6351
for fixed-first, with delayed quiz accuracy in simulation of
0.4575 for the oracle against 0.4125 to 0.4250 for the other
controls and a missing-outcome rate near the predeclared 0.10.
Weakest-modeled keeps its regret advantage over uniform in
every misspecified world, while fast forgetting drops delayed
quiz accuracy in simulation to about 0.26 to 0.28 for every
policy, showing the quiz then mostly measures forgetting. In
the deterministic-oracle limiting case, where one topic's
learning rate strictly dominates and the optimal policy is
known exactly, the oracle is identified as the unique
lowest-regret policy in 100 percent of the 20 seeded worlds.
Every number in this section is measured in simulation:
simulator numbers are never observed user outcomes, simulator
success is not human efficacy, and nothing here activates by
default or promotes a policy. Run it with
`python -m grindbandit.research.student_sim`.

## Decision quality guardrails (research only)

`src/grindbandit/research/guardrails.py` measures whether a policy
keeps serving the whole bank or quietly narrows to easy,
high-frequency tags. The metrics and diagnostic flags were
pre-registered in the GB21 issue before any result was measured:
distinct topics attempted and coverage of the 27-topic universe,
maximum days without practice by topic over the window, the
fraction of eligible Hard exposure and eligible rare-topic
exposure (a rare topic is carried by at most 5 of the 218 bank
problems; six topics qualify), repeated problem-family rate,
acceptance and completion rates where recorded, and model
calibration by difficulty and by rare versus common topic where
solve predictions are recorded. A metric whose fields were never
recorded reports not_measured instead of a fabricated denominator.
Observed metrics require real logs: with no real log supplied,
observed guardrails are not_measured, and scripted history is
never presented as observed. Session reports from
`research/policy_comparison.py` now carry one guardrail event per
pick so the same metrics score any simulated session.

Measured in simulation over 20 seeded 28-day trajectories per
policy at a 60-minute daily budget, production LinTS covers all
27 topics on average, takes Hard problems on 0.121 of steps where
Hard was eligible and rare-topic problems on 0.238 of steps where
one was eligible, and still leaves some topic over the
pre-registered 14-day starvation ceiling in 12 of 20 trajectories
(mean maximum gap 15.8 days), which is exactly the pattern a
proxy average would hide. The guardrails also separate the
shadow policies where it matters: shortest-duration never takes
an eligible Hard problem (exposure 0.000), covers 0.756 of
topics, and reaches the lowest simulated transfer proxy (0.6744
against 0.7652 for LinTS), while cost-aware LinTS takes Hard on
0.002 of eligible steps. The repeated-family flag fires for every
policy at this horizon (rates 0.75 to 0.90): with about 80 to 136
picks drawn from 29 primary families, repeats are structural, so
the rate is read as a comparison across policies rather than a
collapse signal on its own. Calibration gaps by difficulty
average 0.02 to 0.12 across policies in simulation.

Because the baseline diagnostics identified a starvation pattern,
a constrained variant was run in simulation only: a 10-day
starvation ceiling restricts picks to eligible problems touching
a stale topic, with a 0.2 epsilon escape preserving meaningful
randomness, under its own policy version label. In simulation it
cuts the mean maximum gap from 15.8 to 10.6 days, clears the
starvation flag in all 20 trajectories, raises rare-topic
exposure from 0.238 to 0.282, and its simulated transfer
trade-off is +0.0050 against LinTS on the same seeds, so the
coverage gain carries no measured transfer cost inside this
simulated world. Solve rate in simulation moves from 0.767 to
0.735, the expected signature of serving staler topics. Every
number in this section is measured in simulation and labeled
simulated: none of it is an observed user outcome, nothing
activates by default, and production selection, mastery, and
rewards are untouched. Run it with
`python -m grindbandit.research.guardrails`.

## Honest limits

- The reward is model-derived, not a measured learning outcome.
- Selection probabilities and explanation uncertainty are model
  estimates, not measured frequencies or observed proficiency.
- The 7-day review interval and the 30-day forgetting half-life
  are modeling choices, not fitted optima. The interval is a
  starting heuristic for a daily practice habit; no retention
  measurement has been fitted to it.
- Cold-start recommendations depend heavily on the priors.
- Easy-only histories can bias estimated learning gain.
- Ability and difficulty are partly confounded in this bank: half of
  the 10 Hard problems are dp, so a Hard failure on a dp problem
  cannot be cleanly split between topic ability and difficulty.
