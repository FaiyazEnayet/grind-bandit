package com.grindbandit.ope;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.ContextualRow;
import com.grindbandit.policies.SoftmaxLinearPolicy;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;

/**
 * Deterministic Adam contextual doubly robust policy learner with cluster-based
 * sample splitting and honest adoption gate, matching
 * {@code grindbandit.research.ope_policy_learning.learn_policy}.
 */
public final class ContextualDrLearner {

    public record LearningMetrics(
            double bestObjective,
            double cappedFractionAtBest,
            int iterationsRun,
            String winningStart) {
    }

    public record LearnResult(
            boolean estimable,
            boolean adopt,
            List<String> reasons,
            double[] learnedTheta,
            double[] incumbentTheta,
            double temperature,
            double penalty,
            double margin,
            Double propensityClip,
            List<String> constantFeatures,
            ContextualDrEvaluator.ClusterSummary learnedPolicy,
            ContextualDrEvaluator.ClusterSummary incumbentPolicy,
            ContextualDrEvaluator.ClusterSummary difference,
            LearningMetrics learning,
            int learnRows,
            int evalRows) {
    }

    public record ObjectiveAndGrad(double objective, double[] gradient, double cappedFraction) {
    }

    private ContextualDrLearner() {
    }

    public static ObjectiveAndGrad objectiveAndGradient(
            List<ContextualPolicyGate.ParsedRow> rows,
            double[][] qPreds,
            double[] theta,
            double[] incumbent,
            double temperature,
            double penalty,
            Double weightCap,
            Set<Integer> frozenIndices) {
        int n = rows.size();
        int d = theta.length;
        double[] grad = new double[d];
        double totalObj = 0.0;
        int cappedCount = 0;

        for (int i = 0; i < n; i++) {
            ContextualPolicyGate.ParsedRow r = rows.get(i);
            double[] pi = SoftmaxLinearPolicy.probabilities(r.contexts(), theta, temperature);
            double[] qRow = qPreds[i];
            int k = pi.length;

            double direct = 0.0;
            double[] expCtx = new double[d];
            double[] qExpCtx = new double[d];
            for (int a = 0; a < k; a++) {
                double pa = pi[a];
                double qa = qRow[a];
                direct += pa * qa;
                double[] xa = r.contexts().get(a);
                for (int j = 0; j < d; j++) {
                    expCtx[j] += pa * xa[j];
                    qExpCtx[j] += pa * qa * xa[j];
                }
            }

            int chosen = r.chosenIndex();
            double mu = r.chosenLoggingProbability();
            double rawRatio = pi[chosen] / mu;
            boolean capped = weightCap != null && rawRatio > weightCap;
            double ratio = capped ? weightCap : rawRatio;
            if (capped) {
                cappedCount++;
            }
            double residual = r.reward() - qRow[chosen];
            totalObj += direct + ratio * residual;

            double invTemp = 1.0 / temperature;
            double[] xChosen = r.chosenContext();
            for (int j = 0; j < d; j++) {
                double dDirect = (qExpCtx[j] - direct * expCtx[j]) * invTemp;
                double dCorr = capped ? 0.0 : rawRatio * residual * (xChosen[j] - expCtx[j]) * invTemp;
                grad[j] += dDirect + dCorr;
            }
        }

        double obj = totalObj / n;
        double regLoss = 0.0;
        for (int j = 0; j < d; j++) {
            double diff = theta[j] - incumbent[j];
            regLoss += diff * diff;
            grad[j] = grad[j] / n - penalty * diff;
            if (frozenIndices.contains(j)) {
                grad[j] = 0.0;
            }
        }
        obj -= 0.5 * penalty * regLoss;
        return new ObjectiveAndGrad(obj, grad, (double) cappedCount / n);
    }

    public static LearnResult learn(
            List<ContextualRow> rows,
            double[] incumbentTheta,
            double temperature,
            double penalty,
            double margin,
            Double propensityClip,
            int folds,
            double ridgeLambda,
            double[] rewardBounds,
            Double weightCap,
            int iterations,
            double learningRate,
            double learnFraction) {
        MathGuards.requirePositive(temperature, "temperature");
        Double clip = OpeEstimators.validateClip(propensityClip);
        MathGuards.requireAtLeast(folds, 2, "folds");
        MathGuards.requirePositive(ridgeLambda, "ridgeLambda");
        double[] bounds = ContextualPolicyGate.validateRewardBounds(rewardBounds);
        MathGuards.requireNonNegative(penalty, "penalty");
        MathGuards.requireFinite(margin, "margin");
        if (weightCap != null) {
            MathGuards.requirePositive(weightCap, "weightCap");
        }
        MathGuards.requirePositiveInt(iterations, "iterations");
        MathGuards.requirePositive(learningRate, "learningRate");
        MathGuards.requireOpenInterval(learnFraction, 0.0, 1.0, "learnFraction");

        ContextualPolicyGate.ValidationResult validation = ContextualPolicyGate.validateRows(rows, bounds);
        int dim = validation.dimension() == null ? 0 : validation.dimension();
        double[] incumbent = incumbentTheta != null
                ? VectorOps.copy(incumbentTheta)
                : VectorOps.zeros(dim);
        if (validation.dimension() != null) {
            MathGuards.requireMatchingDimension(incumbent, dim, "incumbentTheta");
        }

        if (!validation.isValid()) {
            return new LearnResult(false, false, validation.reasons(), null, incumbent,
                    temperature, penalty, margin, clip, validation.constantFeatures(),
                    null, null, null, null, 0, 0);
        }
        if (validation.allSingleCandidate()) {
            return new LearnResult(false, false,
                    List.of("every row carries a single candidate: theta is unidentifiable"),
                    null, incumbent, temperature, penalty, margin, clip, validation.constantFeatures(),
                    null, null, null, null, 0, 0);
        }

        List<ContextualPolicyGate.ParsedRow> learnRows = new ArrayList<>();
        List<ContextualPolicyGate.ParsedRow> evalRows = new ArrayList<>();
        for (ContextualPolicyGate.ParsedRow r : validation.parsedRows()) {
            if (StableHash.hashUnit(r.cluster()) < learnFraction) {
                learnRows.add(r);
            } else {
                evalRows.add(r);
            }
        }

        List<String> splitReasons = new ArrayList<>();
        if (learnRows.size() < OpeConstants.MIN_SPLIT_ROWS) {
            splitReasons.add("learning split too thin: " + learnRows.size()
                    + " rows < " + OpeConstants.MIN_SPLIT_ROWS);
        }
        if (evalRows.size() < OpeConstants.MIN_SPLIT_ROWS) {
            splitReasons.add("evaluation split too thin: " + evalRows.size()
                    + " rows < " + OpeConstants.MIN_SPLIT_ROWS);
        }
        int learnClusters = ContextualPolicyGate.uniqueClusters(learnRows).size();
        int evalClusters = ContextualPolicyGate.uniqueClusters(evalRows).size();
        if (learnClusters < 2) {
            splitReasons.add("learning split has a single cluster");
        }
        if (evalClusters < OpeConstants.MIN_EVAL_CLUSTERS) {
            splitReasons.add("evaluation split has " + evalClusters
                    + " clusters < " + OpeConstants.MIN_EVAL_CLUSTERS);
        }
        if (!splitReasons.isEmpty()) {
            return new LearnResult(false, false, splitReasons, null, incumbent,
                    temperature, penalty, margin, clip, validation.constantFeatures(),
                    null, null, null, null, learnRows.size(), evalRows.size());
        }

        int effFolds = Math.min(folds, learnClusters);
        int[] rowFolds = ContextualPolicyGate.assignClusterFolds(learnRows, effFolds);
        RidgeRewardModel[] models = RidgeRewardModel.fitCrossFitted(
                learnRows, rowFolds, effFolds, ridgeLambda, bounds);
        double[][] qPreds = new double[learnRows.size()][];
        for (int i = 0; i < learnRows.size(); i++) {
            ContextualPolicyGate.ParsedRow r = learnRows.get(i);
            qPreds[i] = new double[r.contexts().size()];
            for (int a = 0; a < r.contexts().size(); a++) {
                qPreds[i][a] = models[rowFolds[i]].predict(r.contexts().get(a));
            }
        }

        Set<Integer> frozen = Set.copyOf(validation.constantFeatureIndices());
        double[][] allX = new double[learnRows.size()][];
        double[] allY = new double[learnRows.size()];
        for (int i = 0; i < learnRows.size(); i++) {
            allX[i] = learnRows.get(i).chosenContext();
            allY[i] = learnRows.get(i).reward();
        }
        double[] ridgeStart = com.grindbandit.math.LinearSolver.solveRidge(allX, allY, ridgeLambda);
        for (int idx : frozen) {
            ridgeStart[idx] = incumbent[idx];
        }

        double[] bestTheta = Arrays.copyOf(incumbent, dim);
        ObjectiveAndGrad initRes = objectiveAndGradient(
                learnRows, qPreds, bestTheta, incumbent, temperature, penalty, weightCap, frozen);
        double bestObj = initRes.objective();
        double bestCapped = initRes.cappedFraction();
        String winningStart = "incumbent";

        String[] startNames = {"incumbent", "ridge"};
        double[][] starts = {incumbent, ridgeStart};
        for (int s = 0; s < starts.length; s++) {
            double[] theta = Arrays.copyOf(starts[s], dim);
            double[] m = new double[dim];
            double[] v = new double[dim];
            double beta1 = 0.9;
            double beta2 = 0.999;
            double eps = 1e-8;
            for (int t = 1; t <= iterations; t++) {
                ObjectiveAndGrad og = objectiveAndGradient(
                        learnRows, qPreds, theta, incumbent, temperature, penalty, weightCap, frozen);
                if (og.objective() > bestObj) {
                    bestObj = og.objective();
                    bestCapped = og.cappedFraction();
                    bestTheta = Arrays.copyOf(theta, dim);
                    winningStart = startNames[s];
                }
                double b1c = 1.0 - Math.pow(beta1, t);
                double b2c = 1.0 - Math.pow(beta2, t);
                for (int j = 0; j < dim; j++) {
                    if (frozen.contains(j)) {
                        continue;
                    }
                    double g = og.gradient()[j];
                    m[j] = beta1 * m[j] + (1.0 - beta1) * g;
                    v[j] = beta2 * v[j] + (1.0 - beta2) * g * g;
                    double mHat = m[j] / b1c;
                    double vHat = v[j] / b2c;
                    theta[j] += learningRate * mHat / (Math.sqrt(vHat) + eps);
                }
            }
        }

        List<String> gateReasons = new ArrayList<>();
        gateReasons.addAll(ContextualPolicyGate.policyGateReasons(
                evalRows, bestTheta, temperature, "learned policy"));
        gateReasons.addAll(ContextualPolicyGate.policyGateReasons(
                evalRows, incumbent, temperature, "incumbent policy"));
        if (!gateReasons.isEmpty()) {
            return new LearnResult(false, false, gateReasons, bestTheta, incumbent,
                    temperature, penalty, margin, clip, validation.constantFeatures(),
                    null, null, null, new LearningMetrics(bestObj, bestCapped, iterations, winningStart),
                    learnRows.size(), evalRows.size());
        }

        var learnedBundle = ContextualDrEvaluator.computePseudoOutcomes(
                evalRows, bestTheta, temperature, clip, folds, ridgeLambda, bounds);
        var incBundle = ContextualDrEvaluator.computePseudoOutcomes(
                evalRows, incumbent, temperature, clip, folds, ridgeLambda, bounds);
        double[] diffs = VectorOps.sub(learnedBundle.pseudoOutcomes(), incBundle.pseudoOutcomes());

        var learnedSummary = ContextualDrEvaluator.clusterSummary(learnedBundle.pseudoOutcomes(), evalRows);
        var incSummary = ContextualDrEvaluator.clusterSummary(incBundle.pseudoOutcomes(), evalRows);
        var diffSummary = ContextualDrEvaluator.clusterSummary(diffs, evalRows);
        boolean adopt = diffSummary.ci95Low() != null && diffSummary.ci95Low() > margin;

        return new LearnResult(
                true, adopt, List.of(), bestTheta, incumbent,
                temperature, penalty, margin, clip, validation.constantFeatures(),
                learnedSummary, incSummary, diffSummary,
                new LearningMetrics(bestObj, bestCapped, iterations, winningStart),
                learnRows.size(), evalRows.size());
    }

    public static LearnResult learn(List<ContextualRow> rows) {
        return learn(
                rows, null, OpeConstants.DEFAULT_TEMPERATURE, OpeConstants.DEFAULT_PENALTY,
                OpeConstants.DEFAULT_MARGIN, OpeConstants.DEFAULT_PROPENSITY_CLIP,
                OpeConstants.DEFAULT_FOLDS, OpeConstants.DEFAULT_RIDGE_LAMBDA, null,
                OpeConstants.WEIGHT_CAP, OpeConstants.DEFAULT_ITERATIONS,
                OpeConstants.DEFAULT_LEARNING_RATE, OpeConstants.DEFAULT_LEARN_FRACTION);
    }
}
