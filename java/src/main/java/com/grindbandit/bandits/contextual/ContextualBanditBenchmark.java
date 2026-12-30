package com.grindbandit.bandits.contextual;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Standardized contextual bandit benchmarking harness generating synthetic
 * linear, quadratic, and non-stationary contextual environments to compare
 * policies on cumulative regret, average reward, and latency.
 */
public final class ContextualBanditBenchmark {

    public interface ContextualPolicy {
        String name();
        int selectArm(double[] context, Random rng);
        void update(int arm, double[] context, double reward);
    }

    public static final class BenchmarkResult {
        public final String environmentName;
        public final String policyName;
        public final int horizon;
        public final int numSeeds;
        public final double meanReward;
        public final double meanCumulativeRegret;
        public final double stdCumulativeRegret;
        public final double finalRoundOptimalRate;
        public final double meanLatencyMicros;
        public final double[] regretCurve;

        public BenchmarkResult(
                String environmentName,
                String policyName,
                int horizon,
                int numSeeds,
                double meanReward,
                double meanCumulativeRegret,
                double stdCumulativeRegret,
                double finalRoundOptimalRate,
                double meanLatencyMicros,
                double[] regretCurve) {
            this.environmentName = environmentName;
            this.policyName = policyName;
            this.horizon = horizon;
            this.numSeeds = numSeeds;
            this.meanReward = meanReward;
            this.meanCumulativeRegret = meanCumulativeRegret;
            this.stdCumulativeRegret = stdCumulativeRegret;
            this.finalRoundOptimalRate = finalRoundOptimalRate;
            this.meanLatencyMicros = meanLatencyMicros;
            this.regretCurve = regretCurve;
        }
    }

    public static final class SyntheticLinearEnvironment {
        public final String name;
        public final int numArms;
        public final int dim;
        public final double[][] trueWeights;
        public final double noiseStd;
        public final boolean nonStationaryShift;

        public SyntheticLinearEnvironment(
                String name,
                int numArms,
                int dim,
                double noiseStd,
                boolean nonStationaryShift,
                long seed) {
            this.name = name;
            this.numArms = numArms;
            this.dim = dim;
            this.noiseStd = noiseStd;
            this.nonStationaryShift = nonStationaryShift;
            this.trueWeights = new double[numArms][dim];
            Random rng = new Random(seed);
            for (int a = 0; a < numArms; a++) {
                double norm = 0.0;
                for (int d = 0; d < dim; d++) {
                    double v = rng.nextGaussian();
                    trueWeights[a][d] = v;
                    norm += v * v;
                }
                norm = Math.sqrt(Math.max(1e-12, norm));
                for (int d = 0; d < dim; d++) {
                    trueWeights[a][d] /= norm;
                }
            }
        }

        public double[] sampleContext(Random rng) {
            double[] ctx = new double[dim];
            double norm = 0.0;
            for (int d = 0; d < dim; d++) {
                double v = rng.nextGaussian();
                ctx[d] = v;
                norm += v * v;
            }
            norm = Math.sqrt(Math.max(1e-12, norm));
            for (int d = 0; d < dim; d++) {
                ctx[d] /= norm;
            }
            return ctx;
        }

        public double[] expectedRewards(double[] ctx, int step, int horizon) {
            double[] means = new double[numArms];
            boolean shifted = nonStationaryShift && step >= horizon / 2;
            for (int a = 0; a < numArms; a++) {
                int wIdx = shifted ? (a + 1) % numArms : a;
                double dot = 0.0;
                for (int d = 0; d < dim; d++) {
                    dot += trueWeights[wIdx][d] * ctx[d];
                }
                means[a] = dot;
            }
            return means;
        }
    }

    @FunctionalInterface
    public interface PolicyBuilder {
        ContextualPolicy build(int numArms, int dim, long seed);
    }

    private ContextualBanditBenchmark() {}

    public static BenchmarkResult evaluate(
            SyntheticLinearEnvironment env,
            PolicyBuilder builder,
            int horizon,
            int numSeeds,
            long baseSeed) {
        double[] cumRegretCurve = new double[horizon];
        double[] finalRegrets = new double[numSeeds];
        double totalRewardSum = 0.0;
        double optimalTailHits = 0.0;
        double optimalTailCount = 0.0;
        long totalNanos = 0L;
        int tailStart = Math.max(0, (int) Math.floor(0.8 * horizon));
        String policyName = "";

        for (int s = 0; s < numSeeds; s++) {
            long seed = baseSeed + s * 1009L;
            Random envRng = new Random(seed ^ 0x9E3779B97F4A7C15L);
            Random polRng = new Random(seed);
            ContextualPolicy policy = builder.build(env.numArms, env.dim, seed);
            policyName = policy.name();

            double cumReg = 0.0;
            double cumRew = 0.0;

            for (int t = 0; t < horizon; t++) {
                double[] ctx = env.sampleContext(envRng);
                double[] means = env.expectedRewards(ctx, t, horizon);
                int optArm = argmax(means);
                double optVal = means[optArm];

                long t0 = System.nanoTime();
                int chosen = policy.selectArm(ctx, polRng);
                double reward = means[chosen] + env.noiseStd * envRng.nextGaussian();
                policy.update(chosen, ctx, reward);
                totalNanos += (System.nanoTime() - t0);

                cumRew += reward;
                cumReg += (optVal - means[chosen]);
                cumRegretCurve[t] += cumReg;

                if (t >= tailStart) {
                    optimalTailCount += 1.0;
                    if (chosen == optArm) {
                        optimalTailHits += 1.0;
                    }
                }
            }
            totalRewardSum += cumRew;
            finalRegrets[s] = cumReg;
        }

        for (int t = 0; t < horizon; t++) {
            cumRegretCurve[t] /= numSeeds;
        }
        double meanReg = mean(finalRegrets);
        double stdReg = std(finalRegrets, meanReg);
        double meanRew = totalRewardSum / numSeeds;
        double optRate = optimalTailCount > 0.0 ? optimalTailHits / optimalTailCount : 0.0;
        double meanMicros = (totalNanos / 1000.0) / Math.max(1.0, (double) horizon * numSeeds);

        return new BenchmarkResult(
                env.name, policyName, horizon, numSeeds, meanRew, meanReg, stdReg, optRate, meanMicros, cumRegretCurve);
    }

    public static List<BenchmarkResult> runSuite(
            SyntheticLinearEnvironment env,
            List<PolicyBuilder> builders,
            int horizon,
            int numSeeds,
            long baseSeed) {
        List<BenchmarkResult> results = new ArrayList<>();
        for (PolicyBuilder b : builders) {
            results.add(evaluate(env, b, horizon, numSeeds, baseSeed));
        }
        results.sort(Comparator.comparingDouble(r -> r.meanCumulativeRegret));
        return Collections.unmodifiableList(results);
    }

    public static Map<String, Object> toSummaryMap(BenchmarkResult r) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("environment", r.environmentName);
        m.put("policy", r.policyName);
        m.put("horizon", r.horizon);
        m.put("seeds", r.numSeeds);
        m.put("mean_reward", r.meanReward);
        m.put("mean_regret", r.meanCumulativeRegret);
        m.put("std_regret", r.stdCumulativeRegret);
        m.put("tail_optimal_rate", r.finalRoundOptimalRate);
        m.put("latency_us", r.meanLatencyMicros);
        return m;
    }

    public static String formatMarkdownTable(List<BenchmarkResult> results) {
        StringBuilder sb = new StringBuilder();
        sb.append("| Rank | Policy | Env | Mean Reward | Cum Regret | +/- Std | Tail Opt % | Latency (us) |\n");
        sb.append("| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n");
        for (int i = 0; i < results.size(); i++) {
            BenchmarkResult r = results.get(i);
            sb.append(String.format(
                    "| %d | %s | %s | %.3f | %.3f | %.3f | %.1f%% | %.2f |\n",
                    i + 1,
                    r.policyName,
                    r.environmentName,
                    r.meanReward,
                    r.meanCumulativeRegret,
                    r.stdCumulativeRegret,
                    r.finalRoundOptimalRate * 100.0,
                    r.meanLatencyMicros));
        }
        return sb.toString();
    }

    private static int argmax(double[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) best = i;
        }
        return best;
    }

    private static double mean(double[] v) {
        double s = 0.0;
        for (double x : v) s += x;
        return v.length > 0 ? s / v.length : 0.0;
    }

    private static double std(double[] v, double m) {
        if (v.length <= 1) return 0.0;
        double s = 0.0;
        for (double x : v) {
            double d = x - m;
            s += d * d;
        }
        return Math.sqrt(s / (v.length - 1));
    }
}
