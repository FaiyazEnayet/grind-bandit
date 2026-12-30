package com.grindbandit.ope;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.LoggedRow;
import com.grindbandit.model.RecommendationRecord;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.TreeSet;

/**
 * Diagnostics-first off-policy evaluation feasibility gate matching
 * {@code grindbandit.research.ope_diagnostics}.
 *
 * <p>Never coerces malformed rows: every defect becomes a named refusal reason.
 * Only caller errors (malformed target policy probabilities) throw
 * {@link IllegalArgumentException}.
 */
public final class OpeDiagnostics {

    private OpeDiagnostics() {
    }

    public static Map<String, Double> validateTargetProbabilities(Map<String, Double> targetProbabilities) {
        MathGuards.validateProbabilityDistribution(
                targetProbabilities, OpeConstants.PROBABILITY_TOLERANCE, "targetProbabilities");
        return Collections.unmodifiableMap(new LinkedHashMap<>(targetProbabilities));
    }

    private static void flag(Map<String, Integer> defects, String category) {
        defects.merge(category, 1, Integer::sum);
    }

    private static Double mcStandardError(LoggedRow row) {
        Double se = row.loggingProbabilitySe();
        if (se != null) {
            if (Double.isFinite(se) && se >= 0.0 && se <= 0.5) {
                return se;
            }
            return null;
        }
        Integer samples = row.loggingProbabilitySamples();
        if (samples != null && samples > 0) {
            return 0.5 / Math.sqrt(samples);
        }
        return null;
    }

    private static Double recordedPropensity(RecommendationRecord rec, String action) {
        if (rec == null || rec.candidates() == null || rec.candidates().isEmpty()) {
            return null;
        }
        double total = 0.0;
        Double recorded = null;
        for (RecommendationRecord.CandidateEntry cand : rec.candidates()) {
            double p = cand.estimatedSelectionProbability();
            if (!Double.isFinite(p) || p < 0.0 || p > 1.0) {
                return null;
            }
            total += p;
            String cid = String.valueOf(cand.problemId());
            if (cid.equals(action)) {
                if (recorded != null) {
                    return null;
                }
                recorded = p;
            }
        }
        if (Math.abs(total - 1.0) > OpeConstants.RECORDED_PROPENSITY_TOLERANCE) {
            return null;
        }
        return recorded;
    }

    public static DiagnosticsReport diagnose(
            List<LoggedRow> rows,
            Set<String> targetActions,
            Map<String, RecommendationRecord> recommendations,
            Map<String, Double> targetProbabilities) {
        MathGuards.requireNonNull(rows, "rows");
        Map<String, Double> policy = targetProbabilities == null
                ? null
                : validateTargetProbabilities(targetProbabilities);

        List<String> reasons = new ArrayList<>();
        int n = rows.size();

        // 1. Strict row validation.
        Map<String, Integer> defects = new TreeMap<>();
        Set<String> attemptIds = new HashSet<>();
        Set<String> recIds = new HashSet<>();
        for (LoggedRow row : rows) {
            if (row == null) {
                flag(defects, "row is null");
                continue;
            }
            if (row.action() == null || row.action().isBlank()) {
                flag(defects, "missing or invalid action");
            }
            if (row.attemptId() == null || row.attemptId().isBlank()) {
                flag(defects, "missing attempt_id");
            } else if (!attemptIds.add(row.attemptId())) {
                flag(defects, "duplicate attempt_id");
            }
            if (row.recommendationId() != null && !row.recommendationId().isBlank()) {
                if (!recIds.add(row.recommendationId())) {
                    flag(defects, "duplicate recommendation_id");
                }
            }
            if (row.reward() != null && !Double.isFinite(row.reward())) {
                flag(defects, "reward is not a finite number");
            }
            double mu = row.loggingProbability();
            if (!Double.isFinite(mu) || mu <= 0.0 || mu > 1.0) {
                flag(defects, "logging propensity outside (0, 1]");
            }
            double pi = row.targetProbability();
            if (!Double.isFinite(pi) || pi < 0.0 || pi > 1.0) {
                flag(defects, "target probability outside [0, 1]");
            } else if (policy != null && row.action() != null) {
                double policyPi = policy.getOrDefault(row.action(), 0.0);
                if (Math.abs(pi - policyPi) > OpeConstants.PROBABILITY_TOLERANCE) {
                    flag(defects, "row target probability disagrees with the target policy");
                }
            }
            Double se = row.loggingProbabilitySe();
            if (se != null && (!Double.isFinite(se) || se < 0.0 || se > 0.5)) {
                flag(defects, "logging propensity standard error outside [0, 0.5]");
            }
            Integer samples = row.loggingProbabilitySamples();
            if (samples != null && samples <= 0) {
                flag(defects, "logging propensity sample count is not a positive integer");
            }
            if (se != null && Double.isFinite(se) && se >= 0.0 && se <= 0.5
                    && samples != null && samples > 0
                    && Double.isFinite(mu) && mu > 0.0 && mu <= 1.0) {
                double floor = 2.0 / (samples + 2.0);
                if (floor < mu && mu < 1.0 - floor) {
                    double plugIn = Math.sqrt(mu * (1.0 - mu) / samples);
                    if (se < 0.5 * plugIn) {
                        flag(defects, "logging propensity standard error inconsistent with its sample count");
                    }
                }
            }
            if (row.exposureTs() != null && !Double.isFinite(row.exposureTs())) {
                flag(defects, "exposure_ts is not a finite number");
            }
            if (row.outcomeTs() != null && !Double.isFinite(row.outcomeTs())) {
                flag(defects, "outcome_ts is not a finite number");
            }
        }
        for (Map.Entry<String, Integer> entry : defects.entrySet()) {
            reasons.add("invalid rows: " + entry.getValue() + " rows carry a defect ("
                    + entry.getKey() + "); nothing is coerced or repaired");
        }

        // 2. Target actions validation.
        Set<String> validTargets = new TreeSet<>();
        if (targetActions != null) {
            for (String a : targetActions) {
                if (a != null && !a.isBlank()) {
                    validTargets.add(a);
                }
            }
        }
        if (validTargets.isEmpty()) {
            reasons.add("target policy has no action above zero probability");
        }
        if (policy != null && !validTargets.isEmpty()) {
            Set<String> policyActions = new TreeSet<>();
            for (Map.Entry<String, Double> e : policy.entrySet()) {
                if (e.getValue() > 0.0) {
                    policyActions.add(e.getKey());
                }
            }
            if (!validTargets.equals(policyActions)) {
                reasons.add("target_actions disagrees with target_probabilities: gate checks "
                        + validTargets + " but policy takes " + policyActions);
            }
        }

        // 3. Exact exposure linkage.
        DiagnosticsReport.LinkageSummary linkage;
        if (recommendations == null) {
            reasons.add("exact exposure linkage cannot be verified: no recommendation records supplied");
            linkage = new DiagnosticsReport.LinkageSummary(false, 0, n, 0.0, 0, 0, 0);
        } else {
            int linked = 0;
            int mismatches = 0;
            int propMismatches = 0;
            int malformed = 0;
            for (LoggedRow row : rows) {
                if (row == null || row.recommendationId() == null) {
                    continue;
                }
                RecommendationRecord rec = recommendations.get(row.recommendationId());
                if (rec == null) {
                    continue;
                }
                String recAction = String.valueOf(rec.selectedProblemId());
                if (!recAction.equals(row.action())) {
                    mismatches++;
                    continue;
                }
                if (rec.candidates() == null || rec.candidates().isEmpty()) {
                    malformed++;
                    continue;
                }
                Double recorded = recordedPropensity(rec, row.action());
                if (recorded == null) {
                    malformed++;
                    continue;
                }
                if (Double.isFinite(row.loggingProbability())
                        && Math.abs(row.loggingProbability() - recorded)
                        > OpeConstants.RECORDED_PROPENSITY_TOLERANCE) {
                    propMismatches++;
                    continue;
                }
                linked++;
            }
            if (linked < n) {
                reasons.add("exposure linkage incomplete: " + linked + " of " + n
                        + " rows link to the recommendation that served them");
            }
            if (mismatches > 0) {
                reasons.add("exposure linkage mismatch: " + mismatches
                        + " rows log an action different from the one their recommendation selected");
            }
            if (propMismatches > 0) {
                reasons.add("exposure linkage propensity mismatch: " + propMismatches
                        + " rows log a propensity different from the one their recommendation stored");
            }
            if (malformed > 0) {
                reasons.add("malformed recommendation records: " + malformed
                        + " records carry no usable candidate probability for the selected action");
            }
            linkage = new DiagnosticsReport.LinkageSummary(
                    true, linked, n, n == 0 ? 0.0 : (double) linked / n,
                    mismatches, propMismatches, malformed);
        }

        // 4. Missing outcomes.
        int missingOutcomes = 0;
        for (LoggedRow row : rows) {
            if (row != null && row.reward() == null) {
                missingOutcomes++;
            }
        }
        if (missingOutcomes > 0) {
            reasons.add("missing outcomes: " + missingOutcomes
                    + " rows carry no observed reward");
        }

        // 5. Positivity / support.
        Set<String> servedActions = new HashSet<>();
        int zeroPropRows = 0;
        for (LoggedRow row : rows) {
            if (row == null) {
                continue;
            }
            boolean posMu = Double.isFinite(row.loggingProbability()) && row.loggingProbability() > 0.0;
            if (posMu && row.action() != null) {
                servedActions.add(row.action());
            }
            if (Double.isFinite(row.targetProbability()) && row.targetProbability() > 0.0 && !posMu) {
                zeroPropRows++;
            }
        }
        List<String> zeroSupport = new ArrayList<>();
        for (String a : validTargets) {
            if (!servedActions.contains(a)) {
                zeroSupport.add(a);
            }
        }
        double supportFraction = validTargets.isEmpty()
                ? 0.0
                : (double) (validTargets.size() - zeroSupport.size()) / validTargets.size();
        if (!zeroSupport.isEmpty()) {
            reasons.add("zero support: target actions never served with positive logging probability: "
                    + zeroSupport);
        }

        // 6. Propensity Monte Carlo error.
        int uncheckable = 0;
        int mcFailures = 0;
        double maxRelError = 0.0;
        for (LoggedRow row : rows) {
            if (row == null || !Double.isFinite(row.loggingProbability()) || row.loggingProbability() <= 0.0) {
                continue;
            }
            Double se = mcStandardError(row);
            if (se == null) {
                uncheckable++;
                continue;
            }
            double rel = se / row.loggingProbability();
            if (rel > maxRelError) {
                maxRelError = rel;
            }
            if (rel > OpeConstants.MAX_MC_REL_ERROR) {
                mcFailures++;
            }
        }
        if (uncheckable > 0) {
            reasons.add("propensity Monte Carlo error uncheckable on " + uncheckable
                    + " rows: neither a recorded standard error nor a sample count is present");
        }
        if (mcFailures > 0) {
            reasons.add(String.format(
                    "propensity Monte Carlo error too large on %d rows: worst relative error %.3f exceeds %.2f",
                    mcFailures, maxRelError, OpeConstants.MAX_MC_REL_ERROR));
        }

        // 7. Importance weights and Kish effective sample size.
        List<Double> weightList = new ArrayList<>(n);
        for (LoggedRow row : rows) {
            if (row == null) {
                continue;
            }
            double mu = row.loggingProbability();
            double pi = row.targetProbability();
            if (Double.isFinite(mu) && mu > 0.0 && Double.isFinite(pi) && pi >= 0.0) {
                weightList.add(pi / mu);
            }
        }
        double[] weights = new double[weightList.size()];
        double sumW = 0.0;
        double sumW2 = 0.0;
        int aboveCap = 0;
        for (int i = 0; i < weightList.size(); i++) {
            double w = weightList.get(i);
            weights[i] = w;
            sumW += w;
            sumW2 += w * w;
            if (w > OpeConstants.WEIGHT_CAP) {
                aboveCap++;
            }
        }
        Arrays.sort(weights);
        double maxW = weights.length == 0 ? 0.0 : weights[weights.length - 1];
        DiagnosticsReport.WeightReport weightReport = new DiagnosticsReport.WeightReport(
                DescriptiveStats.percentileSorted(weights, 50.0),
                DescriptiveStats.percentileSorted(weights, 90.0),
                DescriptiveStats.percentileSorted(weights, 95.0),
                DescriptiveStats.percentileSorted(weights, 99.0),
                maxW,
                weights.length == 0 ? 0.0 : (double) aboveCap / weights.length);
        if (maxW > OpeConstants.MAX_WEIGHT) {
            reasons.add(String.format(
                    "importance weight %.1f exceeds the hard cap %.1f", maxW, OpeConstants.MAX_WEIGHT));
        }
        double ess = sumW2 > 0.0 ? (sumW * sumW) / sumW2 : 0.0;
        double essFraction = n == 0 ? 0.0 : ess / n;
        if (essFraction < OpeConstants.MIN_ESS_FRACTION) {
            reasons.add(String.format(
                    "effective sample size collapsed: ESS %.1f is %.3f of n=%d, below the %.2f minimum",
                    ess, essFraction, n, OpeConstants.MIN_ESS_FRACTION));
        }

        // 8. Time leakage.
        int leakage = 0;
        int missingOutcomeTs = 0;
        int missingExposureTs = 0;
        for (LoggedRow row : rows) {
            if (row == null || row.reward() == null) {
                continue;
            }
            Double expTs = row.exposureTs();
            Double outTs = row.outcomeTs();
            if (outTs == null) {
                missingOutcomeTs++;
            }
            if (expTs == null) {
                missingExposureTs++;
            } else if (outTs != null && Double.isFinite(expTs) && Double.isFinite(outTs) && outTs < expTs) {
                leakage++;
            }
        }
        if (leakage > 0) {
            reasons.add("time leakage: " + leakage + " outcomes are timestamped before their exposure");
        }
        if (missingOutcomeTs > 0) {
            reasons.add("time leakage: " + missingOutcomeTs + " observed outcomes carry no outcome timestamp");
        }
        if (missingExposureTs > 0) {
            reasons.add("time leakage: " + missingExposureTs
                    + " observed outcomes carry no exposure timestamp");
        }

        // 9. Unique assessment coverage.
        Set<String> observedActions = new TreeSet<>();
        for (LoggedRow row : rows) {
            if (row != null && row.reward() != null && row.action() != null && !row.action().isBlank()) {
                observedActions.add(row.action());
            }
        }
        int coveredCount = 0;
        for (String a : validTargets) {
            if (observedActions.contains(a)) {
                coveredCount++;
            }
        }
        double coverageFraction = validTargets.isEmpty() ? 0.0 : (double) coveredCount / validTargets.size();
        if (coverageFraction < 1.0) {
            reasons.add("unique assessment coverage incomplete: only " + coveredCount + " of "
                    + validTargets.size() + " target actions have an observed outcome");
        }

        // 10. Minimum rows.
        if (n < OpeConstants.MIN_ROWS) {
            reasons.add("too few rows: n=" + n + " is below the " + OpeConstants.MIN_ROWS + " minimum");
        }

        // 11. Contextual logging detection.
        Map<String, double[]> propRange = new HashMap<>();
        for (LoggedRow row : rows) {
            if (row == null || row.action() == null || !Double.isFinite(row.loggingProbability())) {
                continue;
            }
            double mu = row.loggingProbability();
            double[] r = propRange.get(row.action());
            if (r == null) {
                propRange.put(row.action(), new double[] {mu, mu});
            } else {
                r[0] = Math.min(r[0], mu);
                r[1] = Math.max(r[1], mu);
            }
        }
        double maxRange = 0.0;
        for (double[] r : propRange.values()) {
            maxRange = Math.max(maxRange, r[1] - r[0]);
        }

        return new DiagnosticsReport(
                reasons.isEmpty(),
                reasons,
                n,
                defects,
                linkage,
                missingOutcomes,
                new DiagnosticsReport.SupportSummary(supportFraction, zeroSupport, zeroPropRows),
                new DiagnosticsReport.McErrorSummary(maxRelError, mcFailures, uncheckable),
                weightReport,
                ess,
                essFraction,
                new DiagnosticsReport.TimeLeakageSummary(leakage, missingOutcomeTs, missingExposureTs),
                new DiagnosticsReport.CoverageSummary(
                        coverageFraction,
                        new ArrayList<>(observedActions),
                        new ArrayList<>(validTargets)),
                new DiagnosticsReport.ContextualLoggingSummary(
                        maxRange > OpeConstants.RECORDED_PROPENSITY_TOLERANCE, maxRange));
    }
}
