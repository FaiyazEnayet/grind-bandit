package com.grindbandit.io;

import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.WeightDiagnostics;
import com.grindbandit.ope.GatedOpeEngine;
import com.grindbandit.research.Guardrails;
import com.grindbandit.sim.ExperimentSweepRunner;
import com.grindbandit.sim.SimulationRunner;
import java.util.List;
import java.util.Locale;

/**
 * Generates self-contained static HTML diagnostic reports combining policy
 * sweep metrics, calibration reliability SVG diagrams, regret curves,
 * guardrail verdicts, and gated OPE summaries with zero JavaScript dependencies.
 */
public final class HtmlReportBuilder {

    private HtmlReportBuilder() {
    }

    public static String buildReport(
            String title,
            List<ExperimentSweepRunner.PolicyAggregate> sweep,
            CalibrationSummary calibration,
            WeightDiagnostics weights,
            GatedOpeEngine.GatedEstimate ope,
            Guardrails.GuardrailReport guardrails,
            SimulationRunner.SimulationResult featuredRun) {
        StringBuilder sb = new StringBuilder(4096);
        sb.append("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n");
        sb.append("<title>").append(escapeHtml(title)).append("</title>\n");
        sb.append("<style>\n");
        sb.append("body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#111827;line-height:1.5}\n");
        sb.append("h1{font-size:1.6rem;border-bottom:2px solid #e5e7eb;padding-bottom:.5rem}\n");
        sb.append("h2{font-size:1.2rem;margin-top:2rem;color:#1f2937}\n");
        sb.append("table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.9rem}\n");
        sb.append("th,td{border:1px solid #d1d5db;padding:.45rem .65rem;text-align:right}\n");
        sb.append("th:first-child,td:first-child{text-align:left}\n");
        sb.append("th{background:#f3f4f6}\n");
        sb.append(".grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:.75rem;margin:1rem 0}\n");
        sb.append(".card{background:#f9fafb;border:1px solid #e5e7eb;border-radius:6px;padding:.75rem 1rem}\n");
        sb.append(".label{font-size:.75rem;color:#6b7280;text-transform:uppercase}\n");
        sb.append(".val{font-size:1.2rem;font-weight:600;color:#111827}\n");
        sb.append(".ok{color:#047857;font-weight:600}.fail{color:#b91c1c;font-weight:600}\n");
        sb.append("</style>\n</head>\n<body>\n");
        sb.append("<h1>").append(escapeHtml(title)).append("</h1>\n");

        if (calibration != null) {
            sb.append("<h2>Calibration &amp; Importance Weight Diagnostics</h2>\n<div class=\"grid\">\n");
            card(sb, "Brier Score", String.format(Locale.US, "%.6f", calibration.brierScore()));
            card(sb, "Log-Loss", String.format(Locale.US, "%.6f", calibration.logLoss()));
            card(sb, "ECE", String.format(Locale.US, "%.6f", calibration.ece()));
            card(sb, "MCE", String.format(Locale.US, "%.6f", calibration.mce()));
            if (weights != null) {
                card(sb, "Kish ESS Ratio", String.format(Locale.US, "%.2f%%", weights.essRatio() * 100.0));
                card(sb, "Clipped Fraction", String.format(Locale.US, "%.2f%%", weights.clippedFraction() * 100.0));
            }
            sb.append("</div>\n");
            sb.append(SvgChartGenerator.reliabilityDiagramSvg(calibration, 680, 380));
        }

        if (sweep != null && !sweep.isEmpty()) {
            sb.append("<h2>Policy Sweep Comparison</h2>\n<table>\n");
            sb.append("<thead><tr><th>Policy</th><th>Seeds</th><th>Mean Reward</th><th>Mean Regret</th><th>Solve Rate</th><th>Overrun</th></tr></thead>\n<tbody>\n");
            for (ExperimentSweepRunner.PolicyAggregate r : sweep) {
                sb.append(String.format(Locale.US,
                        "<tr><td>%s</td><td>%d</td><td>%.4f</td><td>%.4f</td><td>%.1f%%</td><td>%.1f%%</td></tr>\n",
                        escapeHtml(r.policyName()), r.nSeeds(), r.meanTotalReward(),
                        r.meanCumulativeRegret(), r.meanSolveRate() * 100.0,
                        r.meanBudgetOverrunFraction() * 100.0));
            }
            sb.append("</tbody>\n</table>\n");
        }

        if (featuredRun != null && !featuredRun.trace().isEmpty()) {
            sb.append("<h2>Regret Trajectory</h2>\n");
            sb.append(SvgChartGenerator.regretCurveSvg(featuredRun.trace(), featuredRun.policyName(), 680, 360));
        }

        if (ope != null) {
            sb.append("<h2>Gated Off-Policy Evaluation</h2>\n");
            sb.append("<p>Gate status: <span class=\"").append(ope.estimable() ? "ok\">ESTIMABLE" : "fail\">REFUSED")
                    .append("</span></p>\n");
            if (ope.estimable()) {
                sb.append("<table><thead><tr><th>Estimator</th><th>Value</th><th>SE</th><th>Estimand</th></tr></thead><tbody>\n");
                rowOpe(sb, "IPS", ope.ips().value(), ope.ips().standardError(), ope.ips().estimand());
                rowOpe(sb, "SNIPS", ope.snips().value(), ope.snips().standardError(), ope.snips().estimand());
                rowOpe(sb, "Direct Method", ope.directMethod().value(), ope.directMethod().standardError(), ope.directMethod().estimand());
                rowOpe(sb, "Doubly Robust", ope.doublyRobust().value(), ope.doublyRobust().standardError(), ope.doublyRobust().estimand());
                sb.append("</tbody></table>\n");
            }
        }

        if (guardrails != null) {
            sb.append("<h2>Guardrail Checks</h2>\n<table><thead><tr><th>Check</th><th>Observed</th><th>Threshold</th><th>Status</th></tr></thead><tbody>\n");
            for (Guardrails.CheckResult c : guardrails.checks()) {
                sb.append(String.format(Locale.US,
                        "<tr><td>%s</td><td>%.4f</td><td>%.4f</td><td class=\"%s\">%s</td></tr>\n",
                        escapeHtml(c.checkName()), c.observed(), c.threshold(),
                        c.passed() ? "ok" : "fail", c.passed() ? "PASS" : "FAIL"));
            }
            sb.append("</tbody></table>\n");
        }

        sb.append("</body>\n</html>\n");
        return sb.toString();
    }

    private static void card(StringBuilder sb, String label, String value) {
        sb.append("<div class=\"card\"><div class=\"label\">").append(escapeHtml(label))
                .append("</div><div class=\"val\">").append(escapeHtml(value)).append("</div></div>\n");
    }

    private static void rowOpe(StringBuilder sb, String name, double value, Double se, String estimand) {
        sb.append(String.format(Locale.US,
                "<tr><td>%s</td><td>%.5f</td><td>%s</td><td>%s</td></tr>\n",
                escapeHtml(name), value,
                se == null ? "n/a" : String.format(Locale.US, "%.5f", se),
                escapeHtml(estimand)));
    }

    private static String escapeHtml(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
