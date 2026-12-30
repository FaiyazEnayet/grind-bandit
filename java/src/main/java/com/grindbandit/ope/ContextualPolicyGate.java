package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.ContextualCandidate;
import com.grindbandit.model.ContextualRow;
import com.grindbandit.policies.SoftmaxLinearPolicy;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.TreeSet;

/**
 * Strict validation and positivity/weight gating for contextual OPE rows
 * matching {@code ope_policy_learning._validate_rows} and
 * {@code _policy_gate_reasons}.
 */
public final class ContextualPolicyGate {

    public record ParsedRow(
            String attemptId,
            String cluster,
            String action,
            int chosenIndex,
            List<String> actions,
            List<double[]> contexts,
            double[] loggingProbabilities,
            double reward) {

        public double chosenLoggingProbability() {
            return loggingProbabilities[chosenIndex];
        }

        public double[] chosenContext() {
            return contexts.get(chosenIndex);
        }
    }

    public record ValidationResult(
            List<ParsedRow> parsedRows,
            List<String> reasons,
            Integer dimension,
            String featureVersion,
            List<String> featureNames,
            List<Integer> constantFeatureIndices,
            List<String> constantFeatures,
            boolean allSingleCandidate) {

        public boolean isValid() {
            return reasons.isEmpty();
        }
    }

    private ContextualPolicyGate() {
    }

    public static ValidationResult validateRows(List<ContextualRow> rows, double[] rewardBounds) {
        MathGuards.requireNonNull(rows, "rows");
        List<String> reasons = new ArrayList<>();
        List<ParsedRow> parsed = new ArrayList<>();
        Set<String> seenAttempts = new HashSet<>();
        Set<String> seenRecs = new HashSet<>();
        Integer dimension = null;
        String featureVersion = null;
        List<String> featureNames = null;

        int badRows = 0;
        int missingRewards = 0;
        int outOfBoundsRewards = 0;
        int leakageCount = 0;
        int uncheckableMc = 0;
        int highMc = 0;
        int mixedVersions = 0;
        int mixedDims = 0;
        double maxRelMc = 0.0;

        for (ContextualRow row : rows) {
            if (row == null) {
                badRows++;
                continue;
            }
            if (row.attemptId() == null || row.attemptId().isBlank()
                    || !seenAttempts.add(row.attemptId())) {
                badRows++;
                continue;
            }
            if (row.recommendationId() != null && !row.recommendationId().isBlank()) {
                if (!seenRecs.add(row.recommendationId())) {
                    badRows++;
                    continue;
                }
            }
            if (row.reward() == null) {
                missingRewards++;
                continue;
            }
            if (!Double.isFinite(row.reward())) {
                badRows++;
                continue;
            }
            if (rewardBounds != null && (row.reward() < rewardBounds[0] || row.reward() > rewardBounds[1])) {
                outOfBoundsRewards++;
                continue;
            }
            if (row.exposureTs() == null || row.outcomeTs() == null
                    || !Double.isFinite(row.exposureTs()) || !Double.isFinite(row.outcomeTs())) {
                leakageCount++;
                continue;
            }
            if (row.outcomeTs() < row.exposureTs()
                    || (row.contextTs() != null && Double.isFinite(row.contextTs())
                    && row.contextTs() > row.exposureTs())) {
                leakageCount++;
                continue;
            }
            List<ContextualCandidate> cands = row.candidates();
            if (cands == null || cands.isEmpty() || row.action() == null || row.action().isBlank()) {
                badRows++;
                continue;
            }

            List<String> actions = new ArrayList<>(cands.size());
            List<double[]> contexts = new ArrayList<>(cands.size());
            double[] logProbs = new double[cands.size()];
            int chosenIdx = -1;
            double probSum = 0.0;
            boolean candValid = true;
            Set<String> seenActions = new HashSet<>();

            for (int i = 0; i < cands.size(); i++) {
                ContextualCandidate c = cands.get(i);
                if (c == null || c.action() == null || c.action().isBlank()
                        || !seenActions.add(c.action())) {
                    candValid = false;
                    break;
                }
                double[] ctx = c.context();
                if (ctx == null || ctx.length == 0) {
                    candValid = false;
                    break;
                }
                for (double v : ctx) {
                    if (!Double.isFinite(v)) {
                        candValid = false;
                        break;
                    }
                }
                if (!candValid) {
                    break;
                }
                if (dimension == null) {
                    dimension = ctx.length;
                } else if (ctx.length != dimension) {
                    mixedDims++;
                    candValid = false;
                    break;
                }
                double lp = c.loggingProbability();
                if (!Double.isFinite(lp) || lp < 0.0 || lp > 1.0) {
                    candValid = false;
                    break;
                }
                probSum += lp;
                actions.add(c.action());
                contexts.add(ctx);
                logProbs[i] = lp;
                if (c.action().equals(row.action())) {
                    chosenIdx = i;
                }
            }
            if (!candValid || chosenIdx < 0
                    || Math.abs(probSum - 1.0) > OpeConstants.CANDIDATE_SUM_TOLERANCE
                    || logProbs[chosenIdx] <= 0.0) {
                badRows++;
                continue;
            }

            double chosenMu = logProbs[chosenIdx];
            Double se = row.loggingProbabilitySe();
            if (se == null && row.loggingProbabilitySamples() != null && row.loggingProbabilitySamples() > 0) {
                se = 0.5 / Math.sqrt(row.loggingProbabilitySamples());
            }
            if (se == null || !Double.isFinite(se) || se < 0.0 || se > 0.5) {
                uncheckableMc++;
            } else {
                double rel = se / chosenMu;
                if (rel > maxRelMc) {
                    maxRelMc = rel;
                }
                if (rel > OpeConstants.MAX_MC_REL_ERROR) {
                    highMc++;
                }
            }

            if (row.featureVersion() != null) {
                if (featureVersion == null) {
                    featureVersion = row.featureVersion();
                } else if (!featureVersion.equals(row.featureVersion())) {
                    mixedVersions++;
                }
            }
            if (row.featureNames() != null) {
                if (featureNames == null) {
                    featureNames = row.featureNames();
                } else if (!featureNames.equals(row.featureNames())) {
                    mixedVersions++;
                }
            }

            parsed.add(new ParsedRow(
                    row.attemptId(), row.effectiveCluster(), row.action(),
                    chosenIdx, actions, contexts, logProbs, row.reward()));
        }

        if (rows.isEmpty()) {
            reasons.add("no logged rows supplied");
        }
        if (badRows > 0) {
            reasons.add("invalid contextual rows: " + badRows + " rows failed strict validation");
        }
        if (missingRewards > 0) {
            reasons.add("missing outcomes: " + missingRewards + " rows carry no observed reward");
        }
        if (outOfBoundsRewards > 0) {
            reasons.add("reward bounds violated: " + outOfBoundsRewards + " rows lie outside declared bounds");
        }
        if (leakageCount > 0) {
            reasons.add("time leakage: " + leakageCount + " rows violate context <= exposure <= outcome");
        }
        if (mixedDims > 0) {
            reasons.add("mixed context dimensions across rows");
        }
        if (mixedVersions > 0) {
            reasons.add("mixed feature versions or feature names across rows");
        }
        if (uncheckableMc > 0) {
            reasons.add("propensity Monte Carlo error uncheckable on " + uncheckableMc + " rows");
        }
        if (highMc > 0) {
            reasons.add(String.format(
                    "propensity Monte Carlo error too large on %d rows (max %.3f > %.2f)",
                    highMc, maxRelMc, OpeConstants.MAX_MC_REL_ERROR));
        }

        List<Integer> constIdx = new ArrayList<>();
        List<String> constNames = new ArrayList<>();
        boolean allSingle = !parsed.isEmpty();
        for (ParsedRow r : parsed) {
            if (r.contexts().size() > 1) {
                allSingle = false;
                break;
            }
        }
        if (!parsed.isEmpty() && dimension != null) {
            for (int d = 0; d < dimension; d++) {
                boolean constant = true;
                for (ParsedRow r : parsed) {
                    double lo = r.contexts().get(0)[d];
                    double hi = lo;
                    for (int i = 1; i < r.contexts().size(); i++) {
                        double v = r.contexts().get(i)[d];
                        if (v < lo) {
                            lo = v;
                        }
                        if (v > hi) {
                            hi = v;
                        }
                    }
                    if (hi - lo > OpeConstants.CONSTANT_FEATURE_TOLERANCE) {
                        constant = false;
                        break;
                    }
                }
                if (constant) {
                    constIdx.add(d);
                    constNames.add(featureNames != null && d < featureNames.size()
                            ? featureNames.get(d)
                            : "feature_" + d);
                }
            }
        }

        return new ValidationResult(
                parsed, reasons, dimension, featureVersion, featureNames,
                constIdx, constNames, allSingle);
    }

    /**
     * Checks positivity, hard importance-weight cap (over every candidate, not
     * only the chosen one), and Kish ESS fraction for one softmax policy.
     */
    public static List<String> policyGateReasons(
            List<ParsedRow> rows, double[] theta, double temperature, String label) {
        List<String> reasons = new ArrayList<>();
        if (rows.isEmpty()) {
            reasons.add(label + ": no rows available for gate check");
            return reasons;
        }
        double maxPotentialWeight = 0.0;
        double[] chosenWeights = new double[rows.size()];
        int zeroSupport = 0;

        for (int i = 0; i < rows.size(); i++) {
            ParsedRow r = rows.get(i);
            double[] pi = SoftmaxLinearPolicy.probabilities(r.contexts(), theta, temperature);
            for (int a = 0; a < pi.length; a++) {
                double mu = r.loggingProbabilities()[a];
                if (pi[a] > 0.0 && mu <= 0.0) {
                    zeroSupport++;
                } else if (mu > 0.0) {
                    double pw = pi[a] / mu;
                    if (pw > maxPotentialWeight) {
                        maxPotentialWeight = pw;
                    }
                }
            }
            chosenWeights[i] = pi[r.chosenIndex()] / r.chosenLoggingProbability();
        }
        if (zeroSupport > 0) {
            reasons.add(label + ": zero logging support on " + zeroSupport
                    + " candidate entries with positive target probability");
        }
        if (maxPotentialWeight > OpeConstants.MAX_WEIGHT) {
            reasons.add(String.format(
                    "%s: potential importance weight %.1f exceeds hard cap %.1f",
                    label, maxPotentialWeight, OpeConstants.MAX_WEIGHT));
        }
        double ess = DescriptiveStats.kishEss(chosenWeights);
        double essFraction = ess / rows.size();
        if (essFraction < OpeConstants.MIN_ESS_FRACTION) {
            reasons.add(String.format(
                    "%s: effective sample size collapsed (ESS %.1f is %.3f of n=%d < %.2f)",
                    label, ess, essFraction, rows.size(), OpeConstants.MIN_ESS_FRACTION));
        }
        return reasons;
    }

    public static Set<String> uniqueClusters(List<ParsedRow> rows) {
        Set<String> clusters = new TreeSet<>();
        for (ParsedRow r : rows) {
            clusters.add(r.cluster());
        }
        return clusters;
    }

    public static int[] assignClusterFolds(List<ParsedRow> rows, int folds) {
        String[] unique = uniqueClusters(rows).toArray(new String[0]);
        int nClusters = unique.length;
        int effectiveFolds = Math.min(folds, nClusters);
        MathGuards.requireAtLeast(effectiveFolds, 2, "effectiveFolds");
        var assignment = com.grindbandit.math.StableHash.assignFolds(unique, effectiveFolds);
        java.util.Map<String, Integer> clusterToFold = new java.util.HashMap<>();
        for (int i = 0; i < nClusters; i++) {
            clusterToFold.put(unique[i], assignment.folds()[i]);
        }
        int[] rowFolds = new int[rows.size()];
        for (int i = 0; i < rows.size(); i++) {
            rowFolds[i] = clusterToFold.get(rows.get(i).cluster());
        }
        return rowFolds;
    }

    public static double[] validateRewardBounds(double[] bounds) {
        if (bounds == null) {
            return null;
        }
        if (bounds.length != 2) {
            throw new IllegalArgumentException("rewardBounds must have length 2");
        }
        MathGuards.requireFinite(bounds[0], "rewardBounds[0]");
        MathGuards.requireFinite(bounds[1], "rewardBounds[1]");
        if (bounds[0] >= bounds[1]) {
            throw new IllegalArgumentException("rewardBounds[0] must be strictly less than rewardBounds[1]");
        }
        return Arrays.copyOf(bounds, 2);
    }
}
