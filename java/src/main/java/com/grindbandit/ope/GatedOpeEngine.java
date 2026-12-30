package com.grindbandit.ope;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.LoggedRow;
import com.grindbandit.model.RecommendationRecord;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;

/**
 * Refuse-first off-policy evaluation orchestration matching
 * {@code ope_estimators.estimate}.
 *
 * <p>Diagnostics always run before any estimator executes. If any gate fails,
 * every estimator field is {@code null} so a refusal can never be mistaken for
 * a policy-value estimate.
 */
public final class GatedOpeEngine {

    public record GatedEstimate(
            boolean estimable,
            List<String> reasons,
            DiagnosticsReport diagnostics,
            Double propensityClip,
            EstimatorResult ips,
            EstimatorResult snips,
            EstimatorResult directMethod,
            EstimatorResult doublyRobust,
            EstimatorResult sensitivity) {

        public GatedEstimate {
            reasons = reasons == null ? List.of() : List.copyOf(reasons);
        }
    }

    private GatedOpeEngine() {
    }

    public static GatedEstimate estimate(
            List<LoggedRow> rows,
            Map<String, Double> targetProbabilities,
            Set<String> targetActions,
            Map<String, RecommendationRecord> recommendations,
            Double propensityClip,
            int folds) {
        Map<String, Double> policy = OpeDiagnostics.validateTargetProbabilities(targetProbabilities);
        Double clip = OpeEstimators.validateClip(propensityClip);
        MathGuards.requireAtLeast(folds, 2, "folds");

        Set<String> actions = targetActions;
        if (actions == null) {
            Set<String> derived = new TreeSet<>();
            for (Map.Entry<String, Double> e : policy.entrySet()) {
                if (e.getValue() > 0.0) {
                    derived.add(e.getKey());
                }
            }
            actions = derived;
        }

        DiagnosticsReport diag = OpeDiagnostics.diagnose(rows, actions, recommendations, policy);
        if (!diag.estimable()) {
            return new GatedEstimate(
                    false, diag.reasons(), diag, clip,
                    null, null, null, null, null);
        }

        var checked = OpeEstimators.toChecked(rows, policy);
        EstimatorResult ipsRes = OpeEstimators.ipsChecked(checked, clip);
        EstimatorResult snipsRes = OpeEstimators.snipsChecked(checked, clip);
        EstimatorResult dmRes = OpeEstimators.directChecked(checked, policy);
        EstimatorResult drRes = OpeEstimators.doublyRobustChecked(checked, policy, clip, folds);
        EstimatorResult sensRes = OpeEstimators.trimmedIpsChecked(checked, clip, ipsRes.value());

        return new GatedEstimate(
                true, List.of(), diag, clip,
                ipsRes, snipsRes, dmRes, drRes, sensRes);
    }

    public static GatedEstimate estimate(
            List<LoggedRow> rows,
            Map<String, Double> targetProbabilities,
            Map<String, RecommendationRecord> recommendations) {
        return estimate(
                rows, targetProbabilities, null, recommendations,
                OpeConstants.DEFAULT_PROPENSITY_CLIP, OpeConstants.DEFAULT_FOLDS);
    }
}
