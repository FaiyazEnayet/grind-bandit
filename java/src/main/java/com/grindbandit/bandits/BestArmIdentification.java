package com.grindbandit.bandits;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;
import java.util.function.BiFunction;

/**
 * Pure-exploration best-arm identification algorithms: Successive Elimination
 * (fixed-confidence), Successive Halving (fixed-budget), and Top-Two Thompson Sampling.
 */
public final class BestArmIdentification {

    public record IdentificationResult(
            String algorithm,
            int bestArm,
            double estimatedMean,
            int totalPulls,
            int[] pullsPerArm,
            double[] armMeans) {
    }

    private BestArmIdentification() {
    }

    /**
     * Fixed-confidence Successive Elimination using Hoeffding confidence radii.
     */
    public static IdentificationResult successiveElimination(
            int numArms,
            double delta,
            int maxPullsPerArm,
            BiFunction<Integer, DeterministicRng, Double> oracle,
            long seed) {
        MathGuards.requireAtLeast(numArms, 2, "numArms");
        MathGuards.requireOpenInterval(delta, 0.0, 1.0, "delta");
        MathGuards.requirePositiveInt(maxPullsPerArm, "maxPullsPerArm");
        DeterministicRng rng = new DeterministicRng(seed);

        List<Integer> active = new ArrayList<>();
        for (int a = 0; a < numArms; a++) {
            active.add(a);
        }
        int[] pulls = new int[numArms];
        double[] sums = new double[numArms];
        int totalPulls = 0;

        for (int round = 1; round <= maxPullsPerArm && active.size() > 1; round++) {
            double bestLcb = Double.NEGATIVE_INFINITY;
            for (int arm : active) {
                double r = oracle.apply(arm, rng);
                pulls[arm]++;
                sums[arm] += r;
                totalPulls++;
                double mean = sums[arm] / pulls[arm];
                double rad = hoeffdingRadius(pulls[arm], numArms, delta);
                bestLcb = Math.max(bestLcb, mean - rad);
            }
            List<Integer> next = new ArrayList<>();
            for (int arm : active) {
                double mean = sums[arm] / pulls[arm];
                double rad = hoeffdingRadius(pulls[arm], numArms, delta);
                if (mean + rad >= bestLcb) {
                    next.add(arm);
                }
            }
            active = next.isEmpty() ? List.of(active.get(0)) : next;
        }
        return finalizeResult("successive_elimination", active, pulls, sums, totalPulls);
    }

    /**
     * Fixed-budget Successive Halving allocating geometrically increasing pulls
     * to the top half of surviving arms each stage.
     */
    public static IdentificationResult successiveHalving(
            int numArms,
            int totalBudget,
            BiFunction<Integer, DeterministicRng, Double> oracle,
            long seed) {
        MathGuards.requireAtLeast(numArms, 2, "numArms");
        MathGuards.requireAtLeast(totalBudget, numArms, "totalBudget");
        DeterministicRng rng = new DeterministicRng(seed);

        List<Integer> active = new ArrayList<>();
        for (int a = 0; a < numArms; a++) {
            active.add(a);
        }
        int[] pulls = new int[numArms];
        double[] sums = new double[numArms];
        int totalPulls = 0;
        int rounds = Math.max(1, (int) Math.ceil(Math.log(numArms) / Math.log(2.0)));
        int perRoundBudget = Math.max(1, totalBudget / rounds);

        while (active.size() > 1 && totalPulls < totalBudget) {
            int pullsPerArm = Math.max(1, perRoundBudget / active.size());
            for (int arm : active) {
                for (int k = 0; k < pullsPerArm && totalPulls < totalBudget; k++) {
                    sums[arm] += oracle.apply(arm, rng);
                    pulls[arm]++;
                    totalPulls++;
                }
            }
            active.sort((a, b) -> Double.compare(
                    sums[b] / Math.max(1, pulls[b]),
                    sums[a] / Math.max(1, pulls[a])));
            int keep = Math.max(1, (active.size() + 1) / 2);
            active = new ArrayList<>(active.subList(0, keep));
        }
        return finalizeResult("successive_halving", active, pulls, sums, totalPulls);
    }

    /**
     * Top-Two Thompson Sampling (Russo 2016) for Bernoulli best-arm identification.
     */
    public static IdentificationResult topTwoThompsonSampling(
            int numArms,
            int totalBudget,
            double beta,
            BiFunction<Integer, DeterministicRng, Double> bernoulliOracle,
            long seed) {
        MathGuards.requireAtLeast(numArms, 2, "numArms");
        MathGuards.requirePositiveInt(totalBudget, "totalBudget");
        MathGuards.requireOpenInterval(beta, 0.0, 1.0, "beta");
        DeterministicRng rng = new DeterministicRng(seed);

        BanditRewardPriors.BetaBernoulliPosterior[] post = new BanditRewardPriors.BetaBernoulliPosterior[numArms];
        int[] pulls = new int[numArms];
        double[] sums = new double[numArms];
        for (int a = 0; a < numArms; a++) {
            post[a] = new BanditRewardPriors.BetaBernoulliPosterior(1.0, 1.0);
        }
        for (int t = 0; t < totalBudget; t++) {
            int leader = sampleBestArm(post, rng);
            int chosen = leader;
            if (rng.nextDouble() >= beta) {
                for (int attempt = 0; attempt < 25; attempt++) {
                    int challenger = sampleBestArm(post, rng);
                    if (challenger != leader) {
                        chosen = challenger;
                        break;
                    }
                }
            }
            double r = bernoulliOracle.apply(chosen, rng);
            post[chosen].update(r);
            pulls[chosen]++;
            sums[chosen] += r;
        }
        List<Integer> all = new ArrayList<>();
        for (int a = 0; a < numArms; a++) {
            all.add(a);
        }
        return finalizeResult("top_two_thompson", all, pulls, sums, totalBudget);
    }

    private static int sampleBestArm(BanditRewardPriors.BetaBernoulliPosterior[] post, DeterministicRng rng) {
        int best = 0;
        double bestVal = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < post.length; a++) {
            double s = post[a].sample(rng);
            if (s > bestVal) {
                bestVal = s;
                best = a;
            }
        }
        return best;
    }

    private static double hoeffdingRadius(int pulls, int numArms, double delta) {
        double denom = Math.max(1e-12, delta / (4.0 * numArms * pulls * pulls));
        return Math.sqrt(Math.log(1.0 / denom) / (2.0 * pulls));
    }

    private static IdentificationResult finalizeResult(
            String algo, List<Integer> candidates, int[] pulls, double[] sums, int totalPulls) {
        double[] means = new double[pulls.length];
        for (int a = 0; a < pulls.length; a++) {
            means[a] = pulls[a] > 0 ? sums[a] / pulls[a] : 0.0;
        }
        int best = candidates.get(0);
        for (int a : candidates) {
            if (means[a] > means[best]) {
                best = a;
            }
        }
        return new IdentificationResult(algo, best, means[best], totalPulls, pulls, means);
    }
}
