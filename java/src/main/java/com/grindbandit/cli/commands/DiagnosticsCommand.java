package com.grindbandit.cli.commands;

import com.grindbandit.text.MarkdownReportBuilder;
import com.grindbandit.text.TableFormatter;

import java.util.List;

/**
 * CLI handler emitting compact diagnostics summaries for parity, calibration,
 * and OPE importance-weight health checks.
 */
public final class DiagnosticsCommand {

    private DiagnosticsCommand() {}

    public static String renderSummary(
            String policyName, double ips, double snips, double dr, double ece, double brier, double essRatio) {
        return new MarkdownReportBuilder()
                .title("Bandit Diagnostics: " + policyName)
                .section("OPE & Calibration")
                .table(
                        List.of("Metric", "Value"),
                        List.of(
                                List.of("IPS", String.format("%.6f", ips)),
                                List.of("SNIPS", String.format("%.6f", snips)),
                                List.of("DR", String.format("%.6f", dr)),
                                List.of("ECE", String.format("%.6f", ece)),
                                List.of("Brier", String.format("%.6f", brier)),
                                List.of("ESS Ratio", String.format("%.4f", essRatio))),
                        List.of(TableFormatter.Alignment.LEFT, TableFormatter.Alignment.RIGHT))
                .build();
    }
}
