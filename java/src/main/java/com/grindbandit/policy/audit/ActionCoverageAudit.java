package com.grindbandit.policy.audit;

/**
 * Audits empirical action support across logged data, flagging starved arms
 * whose effective exposure falls below a minimum fraction.
 */
public final class ActionCoverageAudit {

    public static final class Report {
        public final int[] counts;
        public final double[] shares;
        public final int starvedArms;
        public final double shannonEntropy;
        public final double normalizedEntropy;

        public Report(int[] counts, double[] shares, int starvedArms,
                      double shannonEntropy, double normalizedEntropy) {
            this.counts = counts;
            this.shares = shares;
            this.starvedArms = starvedArms;
            this.shannonEntropy = shannonEntropy;
            this.normalizedEntropy = normalizedEntropy;
        }
    }

    private ActionCoverageAudit() {}

    public static Report evaluate(int[] actions, int numActions, double minShareThreshold) {
        int[] counts = new int[numActions];
        for (int a : actions) {
            if (a >= 0 && a < numActions) counts[a]++;
        }
        int total = actions.length;
        double[] shares = new double[numActions];
        int starved = 0;
        double entropy = 0.0;
        for (int a = 0; a < numActions; a++) {
            shares[a] = total == 0 ? 0.0 : (double) counts[a] / total;
            if (shares[a] < minShareThreshold) starved++;
            if (shares[a] > 1e-15) entropy -= shares[a] * Math.log(shares[a]);
        }
        double maxH = numActions > 1 ? Math.log(numActions) : 1.0;
        return new Report(counts, shares, starved, entropy, entropy / maxH);
    }
}
