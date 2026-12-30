package com.grindbandit.simulation;

import java.util.List;

/**
 * Formats multi-policy simulation trajectories into deterministic CSV and
 * Markdown comparison summaries.
 */
public final class SimulationReportFormatter {

    public static final class PolicySnapshot {
        public final String policyName;
        public final double meanReward;
        public final double meanRegret;
        public final double finalAccuracy;
        public final double elapsedMillis;

        public PolicySnapshot(
                String policyName,
                double meanReward,
                double meanRegret,
                double finalAccuracy,
                double elapsedMillis) {
            this.policyName = policyName;
            this.meanReward = meanReward;
            this.meanRegret = meanRegret;
            this.finalAccuracy = finalAccuracy;
            this.elapsedMillis = elapsedMillis;
        }
    }

    private SimulationReportFormatter() {}

    public static String toCsv(List<PolicySnapshot> snapshots) {
        StringBuilder sb = new StringBuilder();
        sb.append("policy,mean_reward,mean_regret,final_accuracy,elapsed_ms\n");
        for (PolicySnapshot s : snapshots) {
            sb.append(String.format("%s,%.6f,%.6f,%.6f,%.3f\n",
                    s.policyName, s.meanReward, s.meanRegret, s.finalAccuracy, s.elapsedMillis));
        }
        return sb.toString();
    }

    public static String toMarkdown(List<PolicySnapshot> snapshots) {
        StringBuilder sb = new StringBuilder();
        sb.append("| Policy | Mean Reward | Mean Regret | Final Accuracy | Elapsed (ms) |\n");
        sb.append("| --- | ---: | ---: | ---: | ---: |\n");
        for (PolicySnapshot s : snapshots) {
            sb.append(String.format("| %s | %.4f | %.4f | %.2f%% | %.2f |\n",
                    s.policyName, s.meanReward, s.meanRegret, s.finalAccuracy * 100.0, s.elapsedMillis));
        }
        return sb.toString();
    }
}
