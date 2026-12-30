package com.grindbandit.fairness;

/**
 * Lipschitz-style individual fairness audit measuring whether similar context
 * vectors receive similar action probability distributions from a policy.
 */
public final class IndividualFairnessAudit {

    public static final class Summary {
        public final double maxLipschitzRatio;
        public final double meanLipschitzRatio;
        public final int violationCount;
        public final int pairCount;

        public Summary(double maxLipschitzRatio, double meanLipschitzRatio,
                       int violationCount, int pairCount) {
            this.maxLipschitzRatio = maxLipschitzRatio;
            this.meanLipschitzRatio = meanLipschitzRatio;
            this.violationCount = violationCount;
            this.pairCount = pairCount;
        }
    }

    private IndividualFairnessAudit() {}

    public static Summary audit(double[][] contexts, double[][] actionProbs, double lipschitzThreshold) {
        int n = contexts.length;
        double maxRatio = 0.0;
        double sumRatio = 0.0;
        int violations = 0;
        int pairs = 0;

        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                double dx = l2Distance(contexts[i], contexts[j]);
                if (dx <= 1e-12) continue;
                double dp = tvDistance(actionProbs[i], actionProbs[j]);
                double ratio = dp / dx;
                sumRatio += ratio;
                if (ratio > maxRatio) maxRatio = ratio;
                if (ratio > lipschitzThreshold) violations++;
                pairs++;
            }
        }
        return new Summary(maxRatio, pairs == 0 ? 0.0 : sumRatio / pairs, violations, pairs);
    }

    private static double l2Distance(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = a[i] - b[i];
            s += d * d;
        }
        return Math.sqrt(s);
    }

    private static double tvDistance(double[] p, double[] q) {
        double s = 0.0;
        for (int i = 0; i < p.length; i++) s += Math.abs(p[i] - q[i]);
        return 0.5 * s;
    }
}
