package com.grindbandit.reporting.ext;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Assembles concise structured Markdown executive summaries combining KPIs,
 * comparative tables, and recommended actions for experiment readouts.
 */
public final class ExecutiveReportBuilder {

    private final String title;
    private final List<String> kpis = new ArrayList<>();
    private final List<String> findings = new ArrayList<>();
    private final List<String> actions = new ArrayList<>();

    public ExecutiveReportBuilder(String title) {
        this.title = title;
    }

    public ExecutiveReportBuilder addKpi(String label, double value, String format) {
        kpis.add(String.format(Locale.ROOT, "| %s | " + format + " |", label, value));
        return this;
    }

    public ExecutiveReportBuilder addFinding(String text) {
        findings.add(text);
        return this;
    }

    public ExecutiveReportBuilder addAction(String text) {
        actions.add(text);
        return this;
    }

    public String buildMarkdown() {
        StringBuilder sb = new StringBuilder();
        sb.append("# ").append(title).append("\n\n");
        if (!kpis.isEmpty()) {
            sb.append("## Metrics\n\n| Metric | Value |\n| --- | --- |\n");
            for (String row : kpis) sb.append(row).append('\n');
            sb.append('\n');
        }
        if (!findings.isEmpty()) {
            sb.append("## Findings\n\n");
            for (String f : findings) sb.append("- ").append(f).append('\n');
            sb.append('\n');
        }
        if (!actions.isEmpty()) {
            sb.append("## Recommended Actions\n\n");
            for (int i = 0; i < actions.size(); i++) {
                sb.append(i + 1).append(". ").append(actions.get(i)).append('\n');
            }
        }
        return sb.toString();
    }
}
