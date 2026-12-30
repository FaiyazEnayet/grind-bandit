package com.grindbandit.ope;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.ContextualRow;
import com.grindbandit.policies.SoftmaxLinearPolicy;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Cross-fitted contextual doubly robust evaluator with cluster-robust standard
 * errors, matching {@code ope_policy_learning.evaluate_contextual_policy}.
 */
public final class ContextualDrEvaluator {

    public record ClusterSummary(
            double value,
            Double standardError,
            Double ci95Low,
            Double ci95High,
            int nClusters) {
    }

    public record EvaluationResult(
            boolean estimable,
            List<String> reasons,
            Double value,
            Double standardError,
            Double ci95Low,
            Double ci95High,
            double confidenceLevel,
            Double propensityClip,
            int clippedRows,
            int nRows,
            int nClusters) {
    }

    public record PseudoOutcomeBundle(double[] pseudoOutcomes, int clippedRows) {
    }

    private ContextualDrEvaluator() {
    }

    public static PseudoOutcomeBundle computePseudoOutcomes(
            List<ContextualPolicyGate.ParsedRow> rows,
            double[] theta,
            double temperature,
            Double propensityClip,
            int folds,
            double ridgeLambda,
            double[] rewardBounds) {
        int n = rows.size();
        int nClusters = ContextualPolicyGate.uniqueClusters(rows).size();
        int effectiveFolds = Math.min(folds, nClusters);
        int[] rowFolds = ContextualPolicyGate.assignClusterFolds(rows, effectiveFolds);
        RidgeRewardModel[] models = RidgeRewardModel.fitCrossFitted(
                rows, rowFolds, effectiveFolds, ridgeLambda, rewardBounds);

        double[] pseudo = new double[n];
        int clipped = 0;
        for (int i = 0; i < n; i++) {
            ContextualPolicyGate.ParsedRow r = rows.get(i);
            RidgeRewardModel model = models[rowFolds[i]];
            double[] pi = SoftmaxLinearPolicy.probabilities(r.contexts(), theta, temperature);
            double direct = 0.0;
            for (int a = 0; a < pi.length; a++) {
                direct += pi[a] * model.predict(r.contexts().get(a));
            }
            double mu = r.chosenLoggingProbability();
            if (propensityClip != null && mu < propensityClip) {
                clipped++;
                mu = propensityClip;
            }
            double weight = pi[r.chosenIndex()] / mu;
            double qChosen = model.predict(r.chosenContext());
            pseudo[i] = direct + weight * (r.reward() - qChosen);
        }
        return new PseudoOutcomeBundle(pseudo, clipped);
    }

    /**
     * Computes mean and cluster-robust standard error of per-row terms.
     */
    public static ClusterSummary clusterSummary(
            double[] values, List<ContextualPolicyGate.ParsedRow> rows) {
        int n = values.length;
        double sum = 0.0;
        for (double v : values) {
            sum += v;
        }
        double mean = sum / n;
        Map<String, Double> clusterResiduals = new HashMap<>();
        for (int i = 0; i < n; i++) {
            clusterResiduals.merge(rows.get(i).cluster(), values[i] - mean, Double::sum);
        }
        int g = clusterResiduals.size();
        if (g < 2) {
            return new ClusterSummary(mean, null, null, null, g);
        }
        double ss = 0.0;
        for (double cr : clusterResiduals.values()) {
            ss += cr * cr;
        }
        double var = ((double) g / (g - 1)) * ss / ((double) n * n);
        double se = Math.sqrt(var);
        double half = OpeConstants.CI_Z * se;
        return new ClusterSummary(mean, se, mean - half, mean + half, g);
    }

    public static EvaluationResult evaluate(
            List<ContextualRow> rows,
            double[] theta,
            double temperature,
            Double propensityClip,
            int folds,
            double ridgeLambda,
            double[] rewardBounds) {
        MathGuards.requirePositive(temperature, "temperature");
        Double clip = OpeEstimators.validateClip(propensityClip);
        MathGuards.requireAtLeast(folds, 2, "folds");
        MathGuards.requirePositive(ridgeLambda, "ridgeLambda");
        double[] bounds = ContextualPolicyGate.validateRewardBounds(rewardBounds);

        ContextualPolicyGate.ValidationResult validation = ContextualPolicyGate.validateRows(rows, bounds);
        List<String> reasons = new java.util.ArrayList<>(validation.reasons());
        if (validation.dimension() != null) {
            MathGuards.requireMatchingDimension(theta, validation.dimension(), "theta");
        }
        if (reasons.isEmpty() && validation.parsedRows().size() < OpeConstants.MIN_SPLIT_ROWS) {
            reasons.add("too few rows: n=" + validation.parsedRows().size()
                    + " is below the " + OpeConstants.MIN_SPLIT_ROWS + " minimum");
        }
        if (reasons.isEmpty() && ContextualPolicyGate.uniqueClusters(validation.parsedRows()).size() < 2) {
            reasons.add("a single cluster cannot be cross-fitted or carry a cluster-robust standard error");
        }
        if (reasons.isEmpty()) {
            reasons.addAll(ContextualPolicyGate.policyGateReasons(
                    validation.parsedRows(), theta, temperature, "policy"));
        }
        if (!reasons.isEmpty()) {
            return new EvaluationResult(
                    false, reasons, null, null, null, null,
                    OpeConstants.CONFIDENCE_LEVEL, clip, 0,
                    validation.parsedRows().size(),
                    ContextualPolicyGate.uniqueClusters(validation.parsedRows()).size());
        }

        PseudoOutcomeBundle bundle = computePseudoOutcomes(
                validation.parsedRows(), theta, temperature, clip, folds, ridgeLambda, bounds);
        ClusterSummary summary = clusterSummary(bundle.pseudoOutcomes(), validation.parsedRows());
        return new EvaluationResult(
                true, List.of(), summary.value(), summary.standardError(),
                summary.ci95Low(), summary.ci95High(),
                OpeConstants.CONFIDENCE_LEVEL, clip, bundle.clippedRows(),
                validation.parsedRows().size(), summary.nClusters());
    }
}
