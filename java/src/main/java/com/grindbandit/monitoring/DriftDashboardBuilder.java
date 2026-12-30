package com.grindbandit.monitoring;

import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Formats monitoring metrics, SLO error budget state, and triggered alerts
 * into a concise Markdown status snapshot.
 */
public final class DriftDashboardBuilder {

    private DriftDashboardBuilder() {}

    public static String render(String title, Map<String, Double> metrics,
                                SloBudgetTracker slo, List<MetricAlertEvaluator.Alert> alerts) {
        StringBuilder sb = new StringBuilder();
        sb.append("# ").append(title).append("\n\n");
        sb.append(String.format(Locale.ROOT,
                "SLO Success Rate: %.4f | Burn Rate: %.2fx | Remaining Budget: %.1f%%\n\n",
                slo.observedSuccessRate(), slo.burnRate(), slo.remainingBudgetFraction() * 100.0));
        sb.append("| Metric | Value |\n| --- | --- |\n");
        for (Map.Entry<String, Double> e : metrics.entrySet()) {
            sb.append(String.format(Locale.ROOT, "| %s | %.6f |\n", e.getKey(), e.getValue()));
        }
        sb.append("\n## Alerts\n");
        if (alerts.isEmpty()) {
            sb.append("No active alerts.\n");
        } else {
            for (MetricAlertEvaluator.Alert a : alerts) {
                sb.append("- [").append(a.severity).append("] ").append(a.message).append('\n');
            }
        }
        return sb.toString();
    }
}
