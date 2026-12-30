package com.grindbandit.ope;

import java.util.List;
import java.util.Map;

/**
 * Structured feasibility diagnostics report returned by
 * {@link OpeDiagnostics#diagnose}.
 */
public record DiagnosticsReport(
        boolean estimable,
        List<String> reasons,
        int nRows,
        Map<String, Integer> invalidRows,
        LinkageSummary linkage,
        int missingOutcomes,
        SupportSummary support,
        McErrorSummary propensityMcError,
        WeightReport importanceWeights,
        double effectiveSampleSize,
        double effectiveSampleSizeFraction,
        TimeLeakageSummary timeLeakage,
        CoverageSummary uniqueAssessmentCoverage,
        ContextualLoggingSummary contextualLogging) {

    public record LinkageSummary(
            boolean checked,
            int linked,
            int total,
            double fraction,
            int mismatches,
            int propensityMismatches,
            int malformedRecords) {
    }

    public record SupportSummary(
            double fraction,
            List<String> zeroSupportActions,
            int zeroPropensityRows) {
    }

    public record McErrorSummary(
            double maxRelativeError,
            int rowsAboveLimit,
            int uncheckableRows) {
    }

    public record WeightReport(
            double p50,
            double p90,
            double p95,
            double p99,
            double max,
            double fractionAboveCap) {
    }

    public record TimeLeakageSummary(
            int count,
            int missingOutcomeTimestamps,
            int missingExposureTimestamps) {
    }

    public record CoverageSummary(
            double fraction,
            List<String> observedActions,
            List<String> targetActions) {
    }

    public record ContextualLoggingSummary(
            boolean propensityVariesWithinAction,
            double maxWithinActionPropensityRange) {
    }

    public DiagnosticsReport {
        reasons = reasons == null ? List.of() : List.copyOf(reasons);
        invalidRows = invalidRows == null ? Map.of() : Map.copyOf(invalidRows);
    }
}
