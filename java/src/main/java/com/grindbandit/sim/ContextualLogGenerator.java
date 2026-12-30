package com.grindbandit.sim;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.ContextualCandidate;
import com.grindbandit.model.ContextualRow;
import com.grindbandit.model.LoggedRow;
import com.grindbandit.model.RecommendationRecord;
import com.grindbandit.policies.SoftmaxLinearPolicy;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Generates deterministic synthetic context-free and contextual logged datasets
 * with exact known propensities and ground-truth policy values for OPE
 * validation and parity testing.
 */
public final class ContextualLogGenerator {

    public record ContextFreeDataset(
            List<LoggedRow> rows,
            Map<String, RecommendationRecord> recommendations,
            Map<String, Double> targetProbabilities,
            Map<String, Double> trueActionRewards,
            double trueTargetValue) {
    }

    public record ContextualDataset(
            List<ContextualRow> rows,
            double[] trueRewardTheta,
            double[] loggingTheta,
            double noiseStdDev) {
    }

    private ContextualLogGenerator() {
    }

    public static ContextFreeDataset generateContextFreeLog(
            int nRows,
            int nActions,
            double noiseStdDev,
            long seed) {
        MathGuards.requirePositiveInt(nRows, "nRows");
        MathGuards.requireAtLeast(nActions, 2, "nActions");
        MathGuards.requireNonNegative(noiseStdDev, "noiseStdDev");

        DeterministicRng rng = new DeterministicRng(seed);
        String[] actions = new String[nActions];
        double[] logProbs = new double[nActions];
        double[] targetProbs = new double[nActions];
        Map<String, Double> trueRewards = new LinkedHashMap<>();
        Map<String, Double> targetMap = new LinkedHashMap<>();

        double logSum = 0.0;
        double targetSum = 0.0;
        for (int a = 0; a < nActions; a++) {
            actions[a] = String.valueOf(100 + a);
            double lp = 0.2 + a * 0.15;
            double tp = 0.15 + (nActions - 1 - a) * 0.18;
            logProbs[a] = lp;
            targetProbs[a] = tp;
            logSum += lp;
            targetSum += tp;
            trueRewards.put(actions[a], 0.25 + 0.55 * ((double) a / (nActions - 1)));
        }
        double trueTargetValue = 0.0;
        for (int a = 0; a < nActions; a++) {
            logProbs[a] /= logSum;
            targetProbs[a] /= targetSum;
            targetMap.put(actions[a], targetProbs[a]);
            trueTargetValue += targetProbs[a] * trueRewards.get(actions[a]);
        }

        int mcSamples = 10_000;
        List<LoggedRow> rows = new ArrayList<>(nRows);
        Map<String, RecommendationRecord> recs = new LinkedHashMap<>();
        for (int i = 0; i < nRows; i++) {
            int chosen = rng.sampleCategorical(logProbs);
            String action = actions[chosen];
            double reward = trueRewards.get(action) + rng.nextNormal(0.0, noiseStdDev);
            double expTs = 1_700_000_000.0 + i * 600.0;
            double outTs = expTs + 120.0;
            String recId = "rec-" + i;
            String attId = "att-" + i;
            double mu = logProbs[chosen];
            double se = Math.sqrt(mu * (1.0 - mu) / mcSamples);

            List<RecommendationRecord.CandidateEntry> entries = new ArrayList<>(nActions);
            for (int a = 0; a < nActions; a++) {
                double p = logProbs[a];
                double pse = Math.sqrt(p * (1.0 - p) / mcSamples);
                entries.add(new RecommendationRecord.CandidateEntry(
                        100 + a, new double[] {0.5, 0.5, 0.5, 0.5, 1.0}, p, pse, 0.0,
                        "new_practice", "synthetic"));
            }
            RecommendationRecord rec = new RecommendationRecord(
                    recId, expTs, "context-v2",
                    List.of("gap_min", "gap_mean", "difficulty_match", "recency", "bias"),
                    seed + i * 13L, seed + i * 13L + 1L, mcSamples,
                    100 + chosen, new double[5], new double[5], null,
                    entries, false, false, 0.1);
            recs.put(recId, rec);
            rows.add(new LoggedRow(attId, recId, action, mu, targetProbs[chosen],
                    reward, expTs, outTs, se, mcSamples));
        }

        return new ContextFreeDataset(rows, recs, targetMap, trueRewards, trueTargetValue);
    }

    public static ContextualDataset generateContextualLog(
            int nClusters,
            int rowsPerCluster,
            int nCandidates,
            double[] trueRewardTheta,
            double[] loggingTheta,
            double noiseStdDev,
            long seed) {
        MathGuards.requireAtLeast(nClusters, 2, "nClusters");
        MathGuards.requirePositiveInt(rowsPerCluster, "rowsPerCluster");
        MathGuards.requireAtLeast(nCandidates, 2, "nCandidates");
        int d = trueRewardTheta.length;
        MathGuards.requireMatchingDimension(loggingTheta, d, "loggingTheta");

        DeterministicRng rng = new DeterministicRng(seed);
        List<ContextualRow> rows = new ArrayList<>(nClusters * rowsPerCluster);
        List<String> featureNames = new ArrayList<>(d);
        for (int j = 0; j < d; j++) {
            featureNames.add(j == d - 1 ? "bias" : "f" + j);
        }

        int counter = 0;
        for (int c = 0; c < nClusters; c++) {
            String clusterId = "learner-" + c;
            for (int r = 0; r < rowsPerCluster; r++) {
                List<double[]> contexts = new ArrayList<>(nCandidates);
                for (int a = 0; a < nCandidates; a++) {
                    double[] ctx = new double[d];
                    for (int j = 0; j < d - 1; j++) {
                        ctx[j] = rng.nextUniform(-1.0, 1.0);
                    }
                    ctx[d - 1] = 1.0;
                    contexts.add(ctx);
                }
                double[] probs = SoftmaxLinearPolicy.probabilities(contexts, loggingTheta, 1.0);
                int chosen = rng.sampleCategorical(probs);
                double expected = VectorOps.dot(trueRewardTheta, contexts.get(chosen));
                double reward = expected + rng.nextNormal(0.0, noiseStdDev);

                List<ContextualCandidate> cands = new ArrayList<>(nCandidates);
                for (int a = 0; a < nCandidates; a++) {
                    cands.add(new ContextualCandidate("p" + a, contexts.get(a), probs[a]));
                }
                double expTs = 1_700_000_000.0 + counter * 300.0;
                int mcSamples = 10_000;
                double se = Math.sqrt(probs[chosen] * (1.0 - probs[chosen]) / mcSamples);
                rows.add(new ContextualRow(
                        "att-" + counter, "rec-" + counter, clusterId,
                        "p" + chosen, cands, reward, expTs, expTs, expTs + 60.0,
                        mcSamples, se, "context-v2", featureNames));
                counter++;
            }
        }
        return new ContextualDataset(rows, VectorOps.copy(trueRewardTheta),
                VectorOps.copy(loggingTheta), noiseStdDev);
    }
}
