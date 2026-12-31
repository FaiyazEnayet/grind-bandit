# `grind-bandit:grind-bandit` Package Manual

A standalone, zero-runtime-dependency contextual bandit and off-policy evaluation (OPE) diagnostics package (`grind-bandit:grind-bandit`, latest release [`v1.4.0`](https://github.com/FaiyazEnayet/grind-bandit/releases/tag/v1.4.0)). It provides propensity calibration, importance-weight diagnostics, cross-fit doubly-robust evaluation, and contextual policy learning with overflow-safe numerical guards.

## Quick start

### Option A: GitHub Packages

Configure the GitHub Packages repository in `settings.xml` (or `pom.xml`) with a token carrying `read:packages`:

```xml
<repositories>
  <repository>
    <id>github</id>
    <url>https://maven.pkg.github.com/FaiyazEnayet/grind-bandit</url>
  </repository>
</repositories>
```

```xml
<dependency>
  <groupId>grind-bandit</groupId>
  <artifactId>grind-bandit</artifactId>
  <version>1.4.0</version>
</dependency>
```

### Option B: Build and test from source

```sh
cd java
mvn test
```

Expected output: the unit and diagnostics test suite passes with zero external runtime dependencies.

## What it includes

- **Contextual bandit core**: Policy scoring, arm selection, and bounded objective guards preventing numerical overflow.
- **Off-policy evaluation**: Cross-fit doubly-robust OPE estimators with explicit logging-propensity handling.
- **Propensity and weight diagnostics**: Calibration checks, effective sample size tracking, and importance-weight tail inspection.
- **Zero runtime dependencies**: Self-contained package built strictly on standard platform libraries.

## Releases

Tagged source archives and release notes are published on the [GitHub Releases](https://github.com/FaiyazEnayet/grind-bandit/releases) page (latest: [`v1.4.0`](https://github.com/FaiyazEnayet/grind-bandit/releases/tag/v1.4.0)).
