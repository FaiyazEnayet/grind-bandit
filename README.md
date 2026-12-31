<p align="center"><img src="docs/readme-banner.svg?v=type-20261017b" alt="Grind-Bandit: Practice recommendations with visible uncertainty" width="1200"></p>

<h1 align="center">Grind-Bandit</h1>

<p align="center">
  <a href="https://github.com/FaiyazEnayet/grind-bandit/actions/workflows/ci.yml"><img src="https://github.com/FaiyazEnayet/grind-bandit/actions/workflows/ci.yml/badge.svg?label=CI&labelColor=24292f" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-MIT-d6b475?labelColor=24292f" alt="License: MIT">
  <img src="https://img.shields.io/badge/Java-17-3776AB?labelColor=24292f" alt="Java 17">
  <img src="https://img.shields.io/badge/built%20with-Java%2017%20%2B%20contextual%20bandits-013243?labelColor=24292f" alt="Built with Java 17 + contextual bandits">
</p>

<p align="center">
  <a href="https://faiyazenayet.github.io/grind-bandit/docs/dashboard.html"><img src="https://img.shields.io/badge/Open-Dashboard-f4edda?style=for-the-badge&labelColor=151416" alt="Open Dashboard"></a>
  <a href="#method"><img src="https://img.shields.io/badge/Explore-Method-4d4248?style=for-the-badge&labelColor=151416" alt="Explore Method"></a>
  <a href="#run-locally"><img src="https://img.shields.io/badge/Run-Locally-211e21?style=for-the-badge&labelColor=151416" alt="Run Locally"></a>
</p>

Grind-Bandit recommends programming practice from logged attempts. It models topic mastery and forgetting, then explains why a particular problem is a useful next step.


<p align="center"><a href="https://faiyazenayet.github.io/grind-bandit/docs/dashboard.html"><img src="docs/demo.gif?v=showcase-20261017b" alt="Grind-Bandit demo"></a></p>


A practice recommendation explains both its opportunity and its uncertainty. Comparing topic estimates with recent attempts and the projected cost of waiting points to a clear next problem. Solving and failing update the learning model differently, so each recommendation reflects the latest evidence about where practice will do the most good.

## Explore

- Compare estimated mastery across 27 topics and inspect the evidence behind a recommendation.
- Switch recommendation samples and explore topic-level forgetting trajectories.
- Keep observed solve rate separate from model-estimated mastery.

## Method

Attempt history updates topic estimates and the bandit state. Recommendations combine estimated learning gain, uncertainty and difficulty fit. The dashboard presents a reproducible scripted history, so the full sequence can be rerun, inspected, and checked end to end.

The model math, with worked numerical examples, is documented in [docs/model.md](docs/model.md); the state file format and its version history in [docs/state-schema.md](docs/state-schema.md).

## Evidence at a glance

| Scope | Recorded result or contract |
| :--- | :--- |
| Problem bank | 218 hand-picked problems across 27 topics |
| Dashboard history | 30 scripted attempts with seed 42 |
| Interpretation | A reproducible demonstration that establishes model behavior and reproducibility, and sets up learning-outcomes measurement as the next evaluation step |
| Doubly-robust OPE (synthetic) | Cross-fitted DR estimates `0.5946` vs `0.5900` truth on 20,000 rows (`0.36x` IPS variance over 100 seeded runs); contextual learned policy gains `+0.2959` over uniform logging (`0.7532` held-out, 95% CI `[0.7235, 0.7829]`, oracle `0.8000`; 20/20 signal adopted, 0/20 null). See [Evaluation protocol](#evaluation-protocol) and [docs/results.png](docs/results.png) |

## Updating this project

Dashboard generator: `scripts/make_dashboard.py`. The local interactive output is `docs/dashboard.html`. The bandit engine and off-policy evaluation diagnostics live under `java/` (versioned independently as `grind-bandit-java` at `0.1.0` in `java/pom.xml`), while the CLI, mastery modeling, dashboard generator, and research scripts live under `src/grindbandit/` and `scripts/`.

## Run locally


```sh
python -m pip install -e .
python -m pip install -r portfolio_ui/requirements.txt
python -m pytest tests -q
python -m grindbandit --help
python scripts/make_dashboard.py
bash java/scripts/build.sh
bash java/scripts/run_tests.sh
```

## Technical design

The learner state separates problem attempts, topic estimates, logs and bandit parameters. Recommendations account for uncertainty and difficulty fit as well as expected learning gain. Forgetting reduces estimated mastery between practice events, so recent practice carries the most weight in the current estimate.

```mermaid
flowchart LR
  N0["Attempt history"] --> N1["Topic and forgetting state"]
  N0["Attempt history"] --> N2["Bandit context"]
  N1["Topic and forgetting state"] --> N3["Recommendation"]
  N2["Bandit context"] --> N3["Recommendation"]
  N3["Recommendation"] --> N4["Explained next problem"]
```

## Evaluation protocol

The committed demonstration scripts a learner with different success tendencies across topics. That setup makes model behavior and reproducibility directly checkable, end to end. The evaluation path from here compares recommendation changes against simple practice policies and extends to human-subject learning studies.

Offline policy comparison is gated the same way. Logged recommendations carry their estimated selection probabilities, and the off-policy evaluation study (`src/grindbandit/research/ope_estimators.py`) first checks whether a log can identify a target policy's value at all: exact exposure linkage, support, propensity Monte Carlo error, importance weights, effective sample size, and time leakage. A log that fails any check returns "not estimable" with named reasons and no numeric value. A log that passes gets inverse propensity scoring, self-normalized IPS, a direct-method baseline, and a cross-fitted doubly robust estimate, each with a standard error and a 95 percent confidence interval, under a declared propensity floor of 0.01 with the clipped row count reported. The machinery is validated on synthetic logged data with a known ground truth: on 20,000 rows with a true policy value of 0.5900, doubly robust estimates 0.5946 with interval [0.5872, 0.6020] and a standard error of 0.00377 against 0.00639 for IPS, and over 100 seeded repetitions its empirical variance is 0.36 times the IPS variance. It estimates nothing from real practice data yet, because the scripted history cannot identify a policy value, and saying so is the point of the gate. The contextual extension (`src/grindbandit/research/ope_policy_learning.py`) learns a softmax policy over the logged candidate contexts by maximizing a cross-fitted doubly robust objective on a learning split, then judges it against the incumbent on held-out rows the learner never saw, split by learner so nobody sits on both sides. Adoption requires the paired held-out difference interval to clear zero; selecting and grading on the same rows would inflate the difference, so the split is the honesty mechanism. On synthetic contextual logs with known truth (4,000 rows, uniform logging worth 0.4667, oracle 0.8000) the learned policy is worth 0.7616 in truth, estimates at 0.7532 with interval [0.7235, 0.7829] on held-out rows, and is adopted; over 20 seeded null repetitions where no action pays more than another it adopts 0 times, and over 20 signal repetitions its interval covers the learned policy's exact true value 19 times. A single learner's log, a context recorded after exposure, mixed feature versions, or a policy that puts mass where logging almost never went all refuse with named reasons and no numeric value.

![How a modeled solve or failure changes the estimate](docs/results.png)

A high topic estimate is a model belief informed by the logged history, and the displayed solve rate is an observed fraction within the demonstration. Together they give two complementary views of progress, and uncertainty is widest during cold start and in sparsely attempted topics, exactly where the model surfaces it most clearly.

## Recommendation log and delayed quizzes

Every `next` pick is appended to the state file as a full recommendation record: the feature version (`context-v2`; older `context-v1` records still replay), the RNG seed behind the Thompson draw, the posterior and per-topic snapshot, and every candidate with its context vector and an estimated selection probability. The probabilities are Monte Carlo estimates from the model posterior (10,000 resamples on a separate RNG stream, add-one smoothed): they quantify how likely the model was to pick each problem. The estimator is checked against the exact two-candidate closed form, and each probability carries its own simulation standard error, reported separately from the smoothed value. Because the record is self-contained, any past pick can be replayed from its logged state and checked against what was actually recommended.

Logging an attempt also schedules a delayed transfer quiz: a different problem on the attempt's lowest-mastery topic, due three days later. The quiz problem is one that has neither been attempted nor already assigned as a quiz whenever such a problem exists; when the topic's unused pool runs out, the schedule says so and the quiz record marks the assignment as a reuse. Record its outcome with `grind-bandit quiz <id> solved|failed` (pending quizzes are listed by `stats`). An outcome is recorded from the due date onward, so each result measures retention after the full delay; `grind-bandit quiz <id> solved|failed --early` records it early as an explicit override. Each recorded outcome stores the actual delay and whether it was early, on time, or late, and `stats` reports recorded outcomes alongside the pending ones. Delayed outcomes are stored in their own part of the state file, separate from attempts and from the model-derived reward on each attempt (the change in modeled mastery, labeled `model_derived_mastery_change`). They stay separate from mastery, the bandit posterior, and every reward, keeping the observational record clean for later comparison. Their scope is later observational comparison, with causal learning studies as a separate future evaluation.

## Code and data

`src/grindbandit/bandit.py` owns recommendations. `mastery.py` handles learning and forgetting estimates. `state.py` stores attempts, recommendation records, and delayed quiz outcomes. The source problem bank and dashboard scripts remain inspectable. `java/` contains the bandit engine and off-policy evaluation diagnostics.


## Package

Use `grind-bandit:grind-bandit` as a standalone zero-runtime-dependency package for contextual bandit scoring, propensity calibration, and doubly-robust off-policy evaluation.

```xml
<dependency>
  <groupId>grind-bandit</groupId>
  <artifactId>grind-bandit</artifactId>
  <version>1.4.0</version>
</dependency>
```

Read the full [package manual](java/README.md) for GitHub Packages setup, source builds, and release details.

## Limitations

- Cold-start recommendations draw on priors first, and the estimates sharpen as logged attempts accumulate.
- The forgetting half-life and difficulty thresholds are explicit, documented modeling choices.
- Estimated learning gain reflects the difficulty mix in the history, so histories spanning a wider difficulty range produce fuller estimates.

## License

[MIT](LICENSE). Third-party datasets, libraries and fonts retain their own terms.
