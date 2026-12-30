package com.grindbandit.cli;

import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.WeightDiagnostics;
import com.grindbandit.io.CsvWriter;
import com.grindbandit.io.JsonWriter;
import com.grindbandit.io.MarkdownReporter;
import com.grindbandit.io.SvgChartGenerator;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.ope.GatedOpeEngine;
import com.grindbandit.policies.LinearThompsonPolicy;
import com.grindbandit.policies.PolicyRegistry;
import com.grindbandit.sim.ContextualLogGenerator;
import com.grindbandit.sim.ExperimentSweepRunner;
import com.grindbandit.sim.LearnerProfile;
import com.grindbandit.sim.SimulationRunner;
import com.grindbandit.sim.SyntheticProblemBank;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Command-line entrypoint for the standalone Java contextual bandit &amp; OPE
 * diagnostics engine.
 */
public final class GrindBanditCli {

    private GrindBanditCli() {
    }

    public static void main(String[] args) throws IOException {
        if (args.length == 0 || "--help".equals(args[0]) || "-h".equals(args[0])) {
            printUsage();
            return;
        }
        String cmd = args[0];
        Map<String, String> opts = parseFlags(args, 1);
        switch (cmd) {
            case "simulate" -> cmdSimulate(opts);
            case "ope" -> cmdOpe(opts);
            case "calibrate" -> cmdCalibrate(opts);
            case "sweep" -> cmdSweep(opts);
            case "benchmark" -> cmdBenchmark(opts);
            case "parity" -> cmdParity(opts);
            case "policies" -> cmdPolicies();
            default -> {
                System.err.println("Unknown command: " + cmd);
                printUsage();
                System.exit(1);
            }
        }
    }

    private static void cmdSimulate(Map<String, String> opts) throws IOException {
        int steps = parseInt(opts, "steps", 60);
        int bankSize = parseInt(opts, "bank", 80);
        long seed = parseLong(opts, "seed", 42L);
        double budget = parseDouble(opts, "budget", 40.0);
        String format = opts.getOrDefault("format", "json");

        var bank = SyntheticProblemBank.generate(bankSize, seed);
        var profile = LearnerProfile.sample("cli-learner", SyntheticProblemBank.DEFAULT_TOPICS, seed + 17L);
        var res = SimulationRunner.run(
                new LinearThompsonPolicy(500), bank, profile, steps, budget, 1.0, seed, true);

        if ("csv".equalsIgnoreCase(format)) {
            System.out.print(CsvWriter.traceCsv(res.trace()));
        } else if ("svg".equalsIgnoreCase(format)) {
            System.out.print(SvgChartGenerator.regretCurveSvg(res.trace(), res.policyName(), 720, 400));
        } else {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("policy", res.policyName());
            out.put("seed", res.seed());
            out.put("steps", res.steps());
            out.put("total_reward", res.totalReward());
            out.put("mean_reward", res.meanReward());
            out.put("cumulative_regret", res.cumulativeRegret());
            out.put("solve_rate", res.solveRate());
            out.put("total_minutes", res.totalMinutes());
            out.put("mean_final_true_skill", res.meanFinalTrueSkill());
            out.put("mean_final_estimated_mastery", res.meanFinalEstimatedMastery());
            System.out.println(JsonWriter.pretty(out));
        }
        if (opts.containsKey("svg-out")) {
            Files.writeString(
                    Path.of(opts.get("svg-out")),
                    SvgChartGenerator.regretCurveSvg(res.trace(), res.policyName(), 720, 400),
                    StandardCharsets.UTF_8);
        }
    }

    private static void cmdOpe(Map<String, String> opts) {
        int rows = parseInt(opts, "rows", 200);
        int actions = parseInt(opts, "actions", 5);
        long seed = parseLong(opts, "seed", 123L);
        String format = opts.getOrDefault("format", "markdown");

        var ds = ContextualLogGenerator.generateContextFreeLog(rows, actions, 0.15, seed);
        var est = GatedOpeEngine.estimate(ds.rows(), ds.targetProbabilities(), ds.recommendations());

        if ("json".equalsIgnoreCase(format)) {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("estimable", est.estimable());
            out.put("n_rows", est.diagnostics().nRows());
            out.put("ess", est.diagnostics().effectiveSampleSize());
            out.put("true_target_value", ds.trueTargetValue());
            out.put("ips", est.ips() == null ? null : est.ips().value());
            out.put("snips", est.snips() == null ? null : est.snips().value());
            out.put("direct_method", est.directMethod() == null ? null : est.directMethod().value());
            out.put("doubly_robust", est.doublyRobust() == null ? null : est.doublyRobust().value());
            System.out.println(JsonWriter.pretty(out));
        } else {
            System.out.print(MarkdownReporter.opeReport(est, ds.trueTargetValue()));
        }
    }

    private static void cmdCalibrate(Map<String, String> opts) throws IOException {
        int n = parseInt(opts, "samples", 500);
        int bins = parseInt(opts, "bins", 10);
        long seed = parseLong(opts, "seed", 77L);
        String format = opts.getOrDefault("format", "markdown");

        DeterministicRng rng = new DeterministicRng(seed);
        double[] probs = new double[n];
        double[] outcomes = new double[n];
        double[] weights = new double[n];
        for (int i = 0; i < n; i++) {
            double p = rng.nextUniform(0.05, 0.95);
            probs[i] = p;
            outcomes[i] = rng.nextBernoulli(p) ? 1.0 : 0.0;
            weights[i] = rng.nextUniform(0.2, 3.0);
        }
        CalibrationSummary cal = CalibrationDiagnostics.evaluateCalibration(probs, outcomes, bins, 1e-12);
        WeightDiagnostics wd = CalibrationDiagnostics.diagnoseImportanceWeights(weights, 2.5);

        if ("json".equalsIgnoreCase(format)) {
            Map<String, Object> out = new LinkedHashMap<>();
            out.put("n_samples", cal.nSamples());
            out.put("brier_score", cal.brierScore());
            out.put("log_loss", cal.logLoss());
            out.put("ece", cal.ece());
            out.put("mce", cal.mce());
            out.put("ess", wd.effectiveSampleSize());
            out.put("ess_ratio", wd.essRatio());
            out.put("clipped_fraction", wd.clippedFraction());
            System.out.println(JsonWriter.pretty(out));
        } else if ("csv".equalsIgnoreCase(format)) {
            System.out.print(CsvWriter.reliabilityBinsCsv(cal.bins()));
        } else {
            System.out.print(MarkdownReporter.calibrationReport(cal, wd));
        }
        if (opts.containsKey("svg-out")) {
            Files.writeString(
                    Path.of(opts.get("svg-out")),
                    SvgChartGenerator.reliabilityDiagramSvg(cal, 680, 420),
                    StandardCharsets.UTF_8);
        }
    }

    private static void cmdSweep(Map<String, String> opts) {
        int bankSize = parseInt(opts, "bank", 60);
        int steps = parseInt(opts, "steps", 40);
        int seeds = parseInt(opts, "seeds", 5);
        long baseSeed = parseLong(opts, "seed", 101L);
        String format = opts.getOrDefault("format", "markdown");

        var cfg = new ExperimentSweepRunner.SweepConfig(bankSize, steps, seeds, 35.0, 1.0, baseSeed);
        var results = ExperimentSweepRunner.runDefaultSweep(cfg);
        if ("csv".equalsIgnoreCase(format)) {
            System.out.print(CsvWriter.sweepSummaryCsv(results));
        } else {
            System.out.print(MarkdownReporter.sweepTable(results));
        }
    }

    private static void cmdBenchmark(Map<String, String> opts) {
        String format = opts.getOrDefault("format", "markdown");
        var results = BenchmarkRunner.runAll();
        if ("json".equalsIgnoreCase(format)) {
            System.out.println(JsonWriter.pretty(BenchmarkRunner.toJsonMap(results)));
        } else {
            System.out.print(BenchmarkRunner.formatTable(results));
        }
    }

    private static void cmdParity(Map<String, String> opts) throws IOException {
        String input = opts.get("input");
        if (input == null || input.isBlank()) {
            throw new IllegalArgumentException("parity command requires --input <path.json>");
        }
        System.out.println(ParityBridge.runFromJsonFile(Path.of(input)));
    }

    private static void cmdPolicies() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("policy_version", PolicyRegistry.POLICY_VERSION);
        out.put("production_policy", PolicyRegistry.activeProductionPolicy());
        out.put("policies", PolicyRegistry.POLICY_NAMES);
        System.out.println(JsonWriter.pretty(out));
    }

    private static Map<String, String> parseFlags(String[] args, int start) {
        Map<String, String> map = new LinkedHashMap<>();
        for (int i = start; i < args.length; i++) {
            String token = args[i];
            if (token.startsWith("--")) {
                String key = token.substring(2);
                if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                    map.put(key, args[++i]);
                } else {
                    map.put(key, "true");
                }
            }
        }
        return map;
    }

    private static int parseInt(Map<String, String> opts, String key, int def) {
        return opts.containsKey(key) ? Integer.parseInt(opts.get(key)) : def;
    }

    private static long parseLong(Map<String, String> opts, String key, long def) {
        return opts.containsKey(key) ? Long.parseLong(opts.get(key)) : def;
    }

    private static double parseDouble(Map<String, String> opts, String key, double def) {
        return opts.containsKey(key) ? Double.parseDouble(opts.get(key)) : def;
    }

    private static void printUsage() {
        System.out.println("""
                grind-bandit Java 17 contextual bandit & OPE diagnostics engine

                Usage:
                  GrindBanditCli <command> [options]

                Commands:
                  simulate   Run a seeded learner simulation (--steps, --bank, --seed, --budget, --format json|csv|svg)
                  ope        Run gated context-free OPE (--rows, --actions, --seed, --format markdown|json)
                  calibrate  Run calibration & ESS diagnostics (--samples, --bins, --seed, --format markdown|json|csv)
                  sweep      Run multi-seed policy sweep (--bank, --steps, --seeds, --format markdown|csv)
                  benchmark  Run microbenchmark suite (--format markdown|json)
                  parity     Execute JSON parity check (--input <file.json>)
                  policies   List registered policy-v1 entries
                """);
    }
}
