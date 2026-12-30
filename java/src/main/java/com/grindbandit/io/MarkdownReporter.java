package com.grindbandit.io;

import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.ReliabilityBin;
import com.grindbandit.calibration.WeightDiagnostics;
import com.grindbandit.ope.EstimatorResult;
import com.grindbandit.ope.GatedOpeEngine;
import com.grindbandit.sim.ExperimentSweepRunner;
import java.util.List;
import java.util.Locale;

/**
 * Generates clean Markdown summary tables for policy sweeps, calibration
 * diagnostics, and gated off-policy evaluation results.
 */
public final class MarkdownReporter {

    private MarkdownReporter() {
    }

    public static String sweepTable(List<ExperimentSweepRunner.PolicyAggregate> rows) {
        StringBuilder sb = new StringBuilder();
        sb.append("| Policy | Seeds | Mean Reward | Reward SE | Mean Regret | Solve Rate | Overrun | Time (ms) |\n");
        sb.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for (ExperimentSweepRunner.PolicyAggregate r : rows) {
            sb.append(String.format(
                    Locale.US,
                    "| %s | %d | %.4f | %s | %.4f | %.1f%% | %.1f%% | %.1f |\n",
                    r.policyName(),
                    r.nSeeds(),
                    r.meanTotalReward(),
                    r.rewardSe() == null ? "n/a" : String.format(Locale.US, "%.4f", r.rewardSe()),
                    r.meanCumulativeRegret(),
                    r.meanSolveRate() * 100.0,
                    r.meanBudgetOverrunFraction() * 100.0,
                    r.elapsedMillis()));
        }
        return sb.toString();
    }

    public static String calibrationReport(CalibrationSummary summary, WeightDiagnostics weights) {
        StringBuilder sb = new StringBuilder();
        sb.append("## Calibration Diagnostics\n\n");
        sb.append(String.format(Locale.US,
                "- Samples: %d\n- Brier Score: %.8f\n- Log-Loss: %.8f\n- ECE: %.8f\n- MCE: %.8f\n\n",
                summary.nSamples(), summary.brierScore(), summary.logLoss(),
                summary.ece(), summary.mce()));
        sb.append("| Bin | Range | Count | Mean Pred | Mean Obs | Abs Gap |\n");
        sb.append("| ---: | --- | ---: | ---: | ---: | ---: |\n");
        for (ReliabilityBin b : summary.bins()) {
            sb.append(String.format(Locale.US,
                    "| %d | [%.2f, %.2f) | %d | %.4f | %.4f | %.4f |\n",
                    b.binIndex(), b.lower(), b.upper(), b.count(),
                    b.meanPredicted(), b.meanObserved(), b.absGap()));
        }
        if (weights != null) {
            sb.append("\n## Importance Weight Diagnostics\n\n");
            sb.append(String.format(Locale.US,
                    "- Mean weight: %.4f\n- Max weight: %.4f\n- Kish ESS: %.2f (%.2f%%)\n- Clipped fraction: %.2f%%\n",
                    weights.meanWeight(), weights.maxWeight(),
                    weights.effectiveSampleSize(), weights.essRatio() * 100.0,
                    weights.clippedFraction() * 100.0));
        }
        return sb.toString();
    }

    public static String opeReport(GatedOpeEngine.GatedEstimate est, Double trueValue) {
        StringBuilder sb = new StringBuilder();
        sb.append("## Gated Off-Policy Evaluation\n\n");
        sb.append("- Estimable: ").append(est.estimable()).append('\n');
        sb.append("- Rows: ").append(est.diagnostics().nRows()).append('\n');
        sb.append(String.format(Locale.US, "- Kish ESS: %.2f (%.3f)\n",
                est.diagnostics().effectiveSampleSize(),
                est.diagnostics().effectiveSampleSizeFraction()));
        if (trueValue != null) {
            sb.append(String.format(Locale.US, "- Ground-truth value: %.6f\n", trueValue));
        }
        if (!est.estimable()) {
            sb.append("\nRefusal reasons:\n");
            for (String reason : est.reasons()) {
                sb.append("- ").append(reason).append('\n');
            }
            return sb.toString();
        }
        sb.append("\n| Estimator | Value | SE | 95% CI | Clipped | Estimand |\n");
        sb.append("| --- | ---: | ---: | --- | ---: | --- |\n");
        appendEstRow(sb, "IPS", est.ips());
        appendEstRow(sb, "SNIPS", est.snips());
        appendEstRow(sb, "Direct Method", est.directMethod());
        appendEstRow(sb, "Doubly Robust", est.doublyRobust());
        appendEstRow(sb, "Trimmed IPS (p95)", est.sensitivity());
        return sb.toString();
    }

    private static void appendEstRow(StringBuilder sb, String name, EstimatorResult r) {
        if (r == null) {
            return;
        }
        String seStr = r.standardError() == null ? "n/a" : String.format(Locale.US, "%.5f", r.standardError());
        String ciStr = r.hasConfidenceInterval()
                ? String.format(Locale.US, "[%.5f, %.5f]", r.ci95Low(), r.ci95High())
                : "n/a";
        sb.append(String.format(Locale.US,
                "| %s | %.5f | %s | %s | %d | %s |\n",
                name, r.value(), seStr, ciStr, r.clippedRows(), r.estimand()));
    }
}
