package com.grindbandit.reporting.ext;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

/**
 * Formats multi-policy OPE comparison rows sorted by primary estimate or
 * effective sample size as Markdown or CSV.
 */
public final class ExperimentComparisonTable {

    public static final class Row {
        public final String policy;
        public final double ips;
        public final double snips;
        public final double dr;
        public final double ess;

        public Row(String policy, double ips, double snips, double dr, double ess) {
            this.policy = policy;
            this.ips = ips;
            this.snips = snips;
            this.dr = dr;
            this.ess = ess;
        }
    }

    private final List<Row> rows = new ArrayList<>();

    public ExperimentComparisonTable add(String policy, double ips, double snips, double dr, double ess) {
        rows.add(new Row(policy, ips, snips, dr, ess));
        return this;
    }

    public List<Row> sortedByDrDescending() {
        List<Row> copy = new ArrayList<>(rows);
        copy.sort(Comparator.comparingDouble((Row r) -> r.dr).reversed());
        return copy;
    }

    public String toMarkdown() {
        StringBuilder sb = new StringBuilder();
        sb.append("| Policy | IPS | SNIPS | DR | ESS |\n| --- | --- | --- | --- | --- |\n");
        for (Row r : sortedByDrDescending()) {
            sb.append(String.format(Locale.ROOT, "| %s | %.4f | %.4f | %.4f | %.1f |\n",
                    r.policy, r.ips, r.snips, r.dr, r.ess));
        }
        return sb.toString();
    }

    public String toCsv() {
        StringBuilder sb = new StringBuilder();
        sb.append("policy,ips,snips,dr,ess\n");
        for (Row r : sortedByDrDescending()) {
            sb.append(String.format(Locale.ROOT, "%s,%.6f,%.6f,%.6f,%.2f\n",
                    r.policy, r.ips, r.snips, r.dr, r.ess));
        }
        return sb.toString();
    }
}
