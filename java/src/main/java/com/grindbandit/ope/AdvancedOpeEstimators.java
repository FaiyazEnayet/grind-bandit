package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.LoggedRow;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Variance-reduced off-policy estimators complementing the core gated suite:
 * Switch-DR (Wang, Agarwal, Dudik 2017) and Doubly Robust with optimistic
 * shrinkage (DRos, Su et al. 2020), plus automatic MSE-proxy parameter tuning.
 */
public final class AdvancedOpeEstimators {

    public record ShrinkageResult(
            double value,
            Double standardError,
            double bestLambda,
            double estimatedMseProxy,
            int nRows) {
    }

    public record SwitchDrResult(
            double value,
            Double standardError,
            double thresholdTau,
            double switchedFraction,
            int nRows) {
    }

    private AdvancedOpeEstimators() {
    }

    /**
     * Switch-DR estimator: uses the direct-method prediction whenever the
     * importance weight {@code pi/mu > tau}, and the doubly robust correction
     * otherwise.
     */
    public static SwitchDrResult switchDr(
            List<LoggedRow> rows,
            Map<String, Double> targetPolicy,
            double thresholdTau,
            Double propensityClip) {
        MathGuards.requireNonEmpty(rows, "rows");
        MathGuards.requirePositive(thresholdTau, "thresholdTau");
        Map<String, Double> policy = OpeDiagnostics.validateTargetProbabilities(targetPolicy);
        Double clip = OpeEstimators.validateClip(propensityClip);

        Map<String, Double> actionMeans = fitActionMeans(rows);
        double directBase = 0.0;
        for (Map.Entry<String, Double> e : policy.entrySet()) {
            directBase += e.getValue() * actionMeans.getOrDefault(e.getKey(), 0.0);
        }

        int n = rows.size();
        double[] terms = new double[n];
        int switched = 0;
        for (int i = 0; i < n; i++) {
            LoggedRow r = rows.get(i);
            if (r.reward() == null) {
                throw new IllegalArgumentException("row " + i + " missing reward");
            }
            double mu = clip != null ? Math.max(r.loggingProbability(), clip) : r.loggingProbability();
            double w = r.targetProbability() / mu;
            if (w <= thresholdTau) {
                double q = actionMeans.getOrDefault(r.action(), 0.0);
                terms[i] = directBase + w * (r.reward() - q);
            } else {
                terms[i] = directBase;
                switched++;
            }
        }
        DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
        return new SwitchDrResult(
                stats.mean(), stats.standardError(), thresholdTau, (double) switched / n, n);
    }

    /**
     * DR with optimistic shrinkage (DRos): shrinks importance weight {@code w}
     * to {@code (lambda * w) / (w^2 + lambda)} for each candidate {@code lambda}
     * and selects the value minimizing estimated bias-squared plus variance.
     */
    public static ShrinkageResult drWithShrinkage(
            List<LoggedRow> rows,
            Map<String, Double> targetPolicy,
            double[] lambdaGrid,
            Double propensityClip) {
        MathGuards.requireNonEmpty(rows, "rows");
        MathGuards.requireNonEmpty(lambdaGrid, "lambdaGrid");
        Map<String, Double> policy = OpeDiagnostics.validateTargetProbabilities(targetPolicy);
        Double clip = OpeEstimators.validateClip(propensityClip);

        Map<String, Double> actionMeans = fitActionMeans(rows);
        double directBase = 0.0;
        for (Map.Entry<String, Double> e : policy.entrySet()) {
            directBase += e.getValue() * actionMeans.getOrDefault(e.getKey(), 0.0);
        }

        int n = rows.size();
        double[] rawW = new double[n];
        double[] residuals = new double[n];
        for (int i = 0; i < n; i++) {
            LoggedRow r = rows.get(i);
            if (r.reward() == null) {
                throw new IllegalArgumentException("row " + i + " missing reward");
            }
            double mu = clip != null ? Math.max(r.loggingProbability(), clip) : r.loggingProbability();
            rawW[i] = r.targetProbability() / mu;
            residuals[i] = r.reward() - actionMeans.getOrDefault(r.action(), 0.0);
        }

        double bestLambda = lambdaGrid[0];
        double bestMse = Double.POSITIVE_INFINITY;
        double bestVal = directBase;
        Double bestSe = null;

        for (double lam : lambdaGrid) {
            MathGuards.requirePositive(lam, "lambda");
            double[] terms = new double[n];
            double biasSum = 0.0;
            for (int i = 0; i < n; i++) {
                double w = rawW[i];
                double shrunkW = (lam * w) / (w * w + lam);
                terms[i] = directBase + shrunkW * residuals[i];
                biasSum += Math.abs(w - shrunkW) * Math.abs(residuals[i]);
            }
            DescriptiveStats.MeanAndSe stats = DescriptiveStats.meanAndSe(terms);
            double varTerm = stats.standardError() == null ? 0.0 : stats.standardError() * stats.standardError();
            double biasTerm = Math.pow(biasSum / n, 2);
            double mseProxy = biasTerm + varTerm;
            if (mseProxy < bestMse) {
                bestMse = mseProxy;
                bestLambda = lam;
                bestVal = stats.mean();
                bestSe = stats.standardError();
            }
        }
        return new ShrinkageResult(bestVal, bestSe, bestLambda, bestMse, n);
    }

    public static double[] defaultLambdaGrid() {
        return new double[] {0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0};
    }

    private static Map<String, Double> fitActionMeans(List<LoggedRow> rows) {
        Map<String, Double> sums = new HashMap<>();
        Map<String, Integer> counts = new HashMap<>();
        for (LoggedRow r : rows) {
            if (r.reward() != null) {
                sums.merge(r.action(), r.reward(), Double::sum);
                counts.merge(r.action(), 1, Integer::sum);
            }
        }
        Map<String, Double> means = new LinkedHashMap<>();
        for (Map.Entry<String, Double> e : sums.entrySet()) {
            means.put(e.getKey(), e.getValue() / counts.get(e.getKey()));
        }
        return means;
    }
}
