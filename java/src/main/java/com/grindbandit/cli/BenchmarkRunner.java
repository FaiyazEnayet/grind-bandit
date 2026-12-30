package com.grindbandit.cli;

import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.model.BanditPosterior;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.ope.GatedOpeEngine;
import com.grindbandit.policies.LinearThompsonPolicy;
import com.grindbandit.sim.ContextualLogGenerator;
import com.grindbandit.sim.SyntheticProblemBank;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Lightweight microbenchmark suite reporting throughput and mean latency per
 * operation for core selection, calibration, and OPE pipelines.
 */
public final class BenchmarkRunner {

    public record BenchmarkResult(String name, int iterations, double totalMs, double meanMicros) {
    }

    private BenchmarkRunner() {
    }

    public static List<BenchmarkResult> runAll() {
        List<Problem> bank = SyntheticProblemBank.generate(200, 42L);
        BanditState state = new BanditState();
        LinearThompsonPolicy lints = new LinearThompsonPolicy(500);
        // Warmup
        lints.select(bank, state, 1_700_000_000.0, 30.0, 1L);

        BenchmarkResult selectBench = bench("lints_select_200_candidates", 200, i ->
                lints.select(bank, state, 1_700_000_000.0, 30.0, 100L + i));

        BanditPosterior post = state.posterior();
        BenchmarkResult observeBench = bench("posterior_observe_5d", 5_000, i ->
                post.copy().observe(new double[] {0.4, 0.3, 0.8, 0.2, 1.0}, 0.25));

        DeterministicRng rng = new DeterministicRng(7L);
        double[] probs = new double[2_000];
        double[] outcomes = new double[2_000];
        for (int i = 0; i < probs.length; i++) {
            probs[i] = rng.nextUniform(0.01, 0.99);
            outcomes[i] = rng.nextBernoulli(probs[i]) ? 1.0 : 0.0;
        }
        BenchmarkResult calBench = bench("calibration_eval_2000_rows", 200, i ->
                CalibrationDiagnostics.evaluateCalibration(probs, outcomes, 10, 1e-12));

        var ds = ContextualLogGenerator.generateContextFreeLog(250, 5, 0.15, 99L);
        BenchmarkResult opeBench = bench("gated_ope_250_rows", 100, i ->
                GatedOpeEngine.estimate(ds.rows(), ds.targetProbabilities(), ds.recommendations()));

        return List.of(selectBench, observeBench, calBench, opeBench);
    }

    private static BenchmarkResult bench(String name, int iterations, java.util.function.IntConsumer task) {
        long t0 = System.nanoTime();
        for (int i = 0; i < iterations; i++) {
            task.accept(i);
        }
        double totalMs = (System.nanoTime() - t0) / 1_000_000.0;
        double meanUs = (totalMs * 1000.0) / iterations;
        return new BenchmarkResult(name, iterations, totalMs, meanUs);
    }

    public static Map<String, Object> toJsonMap(List<BenchmarkResult> results) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("java_version", System.getProperty("java.version"));
        Map<String, Object> entries = new LinkedHashMap<>();
        for (BenchmarkResult r : results) {
            Map<String, Object> m = new LinkedHashMap<>();
            m.put("iterations", r.iterations());
            m.put("total_ms", r.totalMs());
            m.put("mean_us", r.meanMicros());
            entries.put(r.name(), m);
        }
        out.put("benchmarks", entries);
        return out;
    }

    public static String formatTable(List<BenchmarkResult> results) {
        StringBuilder sb = new StringBuilder();
        sb.append("| Benchmark | Iterations | Total (ms) | Mean (us) |\n");
        sb.append("| --- | ---: | ---: | ---: |\n");
        for (BenchmarkResult r : results) {
            sb.append(String.format(Locale.US, "| %s | %d | %.2f | %.2f |\n",
                    r.name(), r.iterations(), r.totalMs(), r.meanMicros()));
        }
        return sb.toString();
    }
}
