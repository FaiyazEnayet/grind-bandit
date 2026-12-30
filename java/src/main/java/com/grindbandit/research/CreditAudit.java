package com.grindbandit.research;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.AttemptRecord;
import com.grindbandit.model.RecommendationRecord;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Exposure and reward attribution audit matching
 * {@code grindbandit.credit_audit}. Verifies that every credited attempt links
 * back to a unique recommendation, that no outcome precedes exposure, and that
 * logged actions match selected problem IDs.
 */
public final class CreditAudit {

    public record AuditReport(
            boolean clean,
            int totalAttempts,
            int linkedAttempts,
            int orphanAttempts,
            int actionMismatches,
            int temporalViolations,
            int duplicateRecommendationCredits,
            List<String> issues) {

        public AuditReport {
            issues = List.copyOf(issues);
        }
    }

    private CreditAudit() {
    }

    public static AuditReport audit(
            List<AttemptRecord> attempts,
            Map<String, RecommendationRecord> recommendations) {
        MathGuards.requireNonNull(attempts, "attempts");
        MathGuards.requireNonNull(recommendations, "recommendations");

        int linked = 0;
        int orphans = 0;
        int mismatches = 0;
        int temporal = 0;
        int duplicates = 0;
        Set<String> creditedRecs = new HashSet<>();
        List<String> issues = new ArrayList<>();

        for (AttemptRecord att : attempts) {
            String recId = att.recommendationId();
            if (recId == null || recId.isBlank()) {
                orphans++;
                continue;
            }
            RecommendationRecord rec = recommendations.get(recId);
            if (rec == null) {
                orphans++;
                issues.add("attempt " + att.attemptId() + " references unknown recommendation " + recId);
                continue;
            }
            if (!creditedRecs.add(recId)) {
                duplicates++;
                issues.add("recommendation " + recId + " credited more than once");
            }
            if (rec.selectedProblemId() != att.problemId()) {
                mismatches++;
                issues.add("attempt " + att.attemptId() + " logged problem " + att.problemId()
                        + " but recommendation " + recId + " selected " + rec.selectedProblemId());
                continue;
            }
            if (att.timestampSeconds() < rec.timestampSeconds()) {
                temporal++;
                issues.add("attempt " + att.attemptId() + " timestamp precedes recommendation " + recId);
                continue;
            }
            linked++;
        }

        boolean clean = orphans == 0 && mismatches == 0 && temporal == 0 && duplicates == 0;
        return new AuditReport(clean, attempts.size(), linked, orphans, mismatches, temporal, duplicates, issues);
    }
}
