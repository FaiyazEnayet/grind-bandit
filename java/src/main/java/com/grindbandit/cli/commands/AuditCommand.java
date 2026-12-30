package com.grindbandit.cli.commands;

import com.grindbandit.analytics.PolicyAuditReport;

/**
 * CLI handler producing structured policy rollout readiness audit reports.
 */
public final class AuditCommand {

    private AuditCommand() {}

    public static String execute(
            String policyName,
            double n,
            double ess,
            double maxWeight,
            double clipFrac,
            double ece,
            double brier,
            double lift,
            double liftLowerCi) {
        PolicyAuditReport.PolicyMetricsInput input = new PolicyAuditReport.PolicyMetricsInput(
                policyName, n, ess, maxWeight, clipFrac, ece, brier, lift, liftLowerCi);
        return PolicyAuditReport.evaluate(input).toMarkdown();
    }
}
