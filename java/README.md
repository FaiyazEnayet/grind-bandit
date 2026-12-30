# grind-bandit Java Engine

Zero-external-dependency Java 17 contextual bandit, simulation, calibration, and off-policy evaluation (OPE) diagnostics engine matching the numerical semantics of the Python `grind-bandit` library.

## Highlights

- **Zero runtime dependencies**: compiles cleanly with standard JDK 17+ (`javac` / `java`). Optional `pom.xml` is provided for Maven builds.
- **Core parity**: exact numerical parity with `calibration_diagnostics.py` (Brier score, clipped binary log-loss, ECE/MCE reliability bins, Kish effective sample size), `ope_diagnostics.py`, `ope_estimators.py` (IPS, clipped IPS, SNIPS, Direct Method, Doubly Robust), `mastery.py`, `bandit.py`, and `policies/time_aware.py`.
- **Modular packages**: contextual and non-stationary bandits (`bandits/`, `policies/`), slate bandits (`bandits/slate/`), causal inference (`causal/`), experiment analysis (`experiment/`, `experiment/ab/`), statistical tests (`stats/`, `stats/hypothesis/`, `stats/nonparametric/`), linear algebra (`linalg/`, `linalg/ext/`), probabilistic sketches (`data/sketch/`), data prep (`data/prep/`), fairness/monitoring/attribution (`fairness/`, `monitoring/`, `attribution/`), replay buffers (`replay/`), curriculum models (`curriculum/`), deterministic I/O (`io/`, `io/formats/`, `io/pipeline/`), and Markdown/HTML/SVG reporters (`reporting/`, `io/export/`).
- **CLI runner**: `com.grindbandit.cli.GrindBanditCli` supports `simulate`, `ope`, `calibrate`, `sweep`, `benchmark`, `parity`, and `policies`.

## Build and Test

```bash
cd java
./scripts/build.sh
./scripts/run_tests.sh
python3 scripts/verify_parity.py
```

## CLI Examples

```bash
java -cp java/build/main com.grindbandit.cli.GrindBanditCli policies
java -cp java/build/main com.grindbandit.cli.GrindBanditCli calibrate
java -cp java/build/main com.grindbandit.cli.GrindBanditCli ope
java -cp java/build/main com.grindbandit.cli.GrindBanditCli simulate
```

## Structure

- `src/main/java/com/grindbandit/` - Main library packages and CLI entry point.
- `src/test/java/com/grindbandit/` - 42 self-contained Java test suites executed via `com.grindbandit.AllTests`.
- `scripts/` - Build, test runner, and Python-vs-Java numerical parity scripts.
