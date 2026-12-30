package com.grindbandit;

import com.grindbandit.analytics.CohortRetentionAnalyzer;
import com.grindbandit.analytics.ExperimentScorecard;
import com.grindbandit.analytics.FunnelAnalyzer;
import com.grindbandit.analytics.PolicyAuditReport;
import com.grindbandit.analytics.SegmentBreakdownAnalyzer;
import com.grindbandit.analytics.UpliftCurveEvaluator;

import java.util.List;
import java.util.Map;

/**
 * Unit tests for com.grindbandit.analytics classes.
 */
public final class AnalyticsTest {

    public static void runAll() {
        testCohortRetention();
        testFunnelAnalyzer();
        testUpliftCurve();
        testPolicyAudit();
        testExperimentScorecard();
        testSegmentBreakdown();
    }

    private static void testCohortRetention() {
        List<CohortRetentionAnalyzer.RetentionEvent> events = List.of(
                new CohortRetentionAnalyzer.RetentionEvent("u1", "2026-W01", 0, 1.0),
                new CohortRetentionAnalyzer.RetentionEvent("u1", "2026-W01", 1, 2.0),
                new CohortRetentionAnalyzer.RetentionEvent("u1", "2026-W01", 2, 1.0),
                new CohortRetentionAnalyzer.RetentionEvent("u2", "2026-W01", 0, 1.0),
                new CohortRetentionAnalyzer.RetentionEvent("u2", "2026-W01", 1, 1.0),
                new CohortRetentionAnalyzer.RetentionEvent("u3", "2026-W02", 0, 1.0),
                new CohortRetentionAnalyzer.RetentionEvent("u4", "2026-W02", 0, 1.0),
                new CohortRetentionAnalyzer.RetentionEvent("u4", "2026-W02", 1, 1.0));
        CohortRetentionAnalyzer.RetentionReport report = CohortRetentionAnalyzer.analyze(events);
        TestAssert.assertEquals(2, report.rows.size(), "Two cohorts");
        TestAssert.assertNear(1.0, report.retentionAt(0), 1e-12, "Period 0 retention is 100%");
        TestAssert.assertNear(0.75, report.retentionAt(1), 1e-12, "Period 1 weighted retention");
        TestAssert.assertNear(0.25, report.retentionAt(2), 1e-12, "Period 2 weighted retention");
        TestAssert.assertNear(0.25,
                CohortRetentionAnalyzer.estimateChurnHazard(report, 0, 1), 1e-12, "Churn hazard P0->P1");
        TestAssert.assertTrue(report.areaUnderCurve() > 1.0, "Positive retention AUC");
        TestAssert.assertTrue(report.toMarkdown().contains("Weighted Avg"), "Markdown contains summary row");
    }

    private static void testFunnelAnalyzer() {
        List<FunnelAnalyzer.StepEvent> events = List.of(
                new FunnelAnalyzer.StepEvent("a", "view", 0, "web"),
                new FunnelAnalyzer.StepEvent("a", "start", 1000, "web"),
                new FunnelAnalyzer.StepEvent("a", "finish", 3000, "web"),
                new FunnelAnalyzer.StepEvent("b", "view", 0, "web"),
                new FunnelAnalyzer.StepEvent("b", "start", 2000, "web"),
                new FunnelAnalyzer.StepEvent("c", "view", 0, "mobile"));
        List<String> steps = List.of("view", "start", "finish");
        FunnelAnalyzer.FunnelReport report = FunnelAnalyzer.compute(events, steps, 10_000);
        TestAssert.assertEquals(3, report.enteredCount, "3 actors entered");
        TestAssert.assertEquals(1, report.completedCount, "1 actor finished");
        TestAssert.assertNear(1.0 / 3.0, report.endToEndRate, 1e-12, "End to end conversion");
        TestAssert.assertEquals("finish", report.biggestDropOffStep(), "Biggest drop-off step");

        Map<String, FunnelAnalyzer.FunnelReport> segs = FunnelAnalyzer.computeBySegment(events, steps, 10_000);
        TestAssert.assertEquals(2, segs.size(), "Two segments");
        TestAssert.assertEquals(2, segs.get("web").enteredCount, "Web segment count");
    }

    private static void testUpliftCurve() {
        double[] scores = {0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2};
        int[] treatment = {1, 0, 1, 0, 1, 0, 1, 0};
        double[] outcome = {1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0};
        UpliftCurveEvaluator.UpliftResult res = UpliftCurveEvaluator.evaluate(scores, treatment, outcome, 4);
        TestAssert.assertEquals(5, res.fractions.length, "Fractions length = bins + 1");
        TestAssert.assertTrue(res.qiniCoefficient > 0.0, "Good uplift ranking yields positive Qini");
        TestAssert.assertTrue(UpliftCurveEvaluator.optimalTargetingFraction(res) <= 1.0, "Valid target fraction");

        UpliftCurveEvaluator.DecileRow[] deciles =
                UpliftCurveEvaluator.computeDeciles(scores, treatment, outcome, 2);
        TestAssert.assertEquals(2, deciles.length, "Two quantile buckets");
        TestAssert.assertTrue(deciles[0].uplift > deciles[1].uplift, "Top half beats bottom half");
    }

    private static void testPolicyAudit() {
        PolicyAuditReport.PolicyMetricsInput good = new PolicyAuditReport.PolicyMetricsInput(
                "linucb_v2", 1000, 600, 8.0, 0.02, 0.02, 0.16, 0.05, 0.01);
        PolicyAuditReport.AuditSummary pass = PolicyAuditReport.evaluate(good);
        TestAssert.assertEquals(PolicyAuditReport.GateStatus.PASS, pass.overallStatus, "Healthy policy passes");
        TestAssert.assertTrue(pass.isReadyForRollout(), "Ready for rollout");

        PolicyAuditReport.PolicyMetricsInput bad = new PolicyAuditReport.PolicyMetricsInput(
                "aggressive", 1000, 50, 90.0, 0.25, 0.15, 0.35, -0.01, -0.05);
        PolicyAuditReport.AuditSummary fail = PolicyAuditReport.evaluate(bad);
        TestAssert.assertEquals(PolicyAuditReport.GateStatus.FAIL, fail.overallStatus, "Unsafe policy fails");
        TestAssert.assertFalse(fail.isReadyForRollout(), "Blocked from rollout");
    }

    private static void testExperimentScorecard() {
        List<ExperimentScorecard.MetricDefinition> defs = List.of(
                new ExperimentScorecard.MetricDefinition("reward", 0.6, true),
                new ExperimentScorecard.MetricDefinition("ece", 0.4, false));
        List<ExperimentScorecard.CandidateMetrics> candidates = List.of(
                new ExperimentScorecard.CandidateMetrics("p1", Map.of("reward", 0.80, "ece", 0.02)),
                new ExperimentScorecard.CandidateMetrics("p2", Map.of("reward", 0.60, "ece", 0.10)));
        List<ExperimentScorecard.ScoredCandidate> ranked = ExperimentScorecard.scoreAndRank(candidates, defs);
        TestAssert.assertEquals("p1", ranked.get(0).name, "Better policy ranks #1");
        TestAssert.assertNear(1.0, ranked.get(0).compositeScore, 1e-12, "Top score is 1.0");
        TestAssert.assertNear(0.0, ranked.get(1).compositeScore, 1e-12, "Bottom score is 0.0");
    }

    private static void testSegmentBreakdown() {
        List<SegmentBreakdownAnalyzer.Observation> obs = List.of(
                new SegmentBreakdownAnalyzer.Observation("novice", 0.8, 0.5, 0.5),
                new SegmentBreakdownAnalyzer.Observation("novice", 0.9, 0.4, 0.5),
                new SegmentBreakdownAnalyzer.Observation("advanced", 0.4, 0.6, 0.5),
                new SegmentBreakdownAnalyzer.Observation("advanced", 0.5, 0.7, 0.5));
        List<SegmentBreakdownAnalyzer.SegmentStats> stats = SegmentBreakdownAnalyzer.analyze(obs);
        TestAssert.assertEquals(2, stats.size(), "Two segments");
        TestAssert.assertEquals("novice", stats.get(0).segment, "Sorted by lift desc");
        TestAssert.assertTrue(SegmentBreakdownAnalyzer.heterogeneityIndex(stats) > 0.2,
                "Heterogeneity index detects divergent segments");
    }
}
