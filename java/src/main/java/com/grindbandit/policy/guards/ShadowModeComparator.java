package com.grindbandit.policy.guards;

/**
 * Compares primary and shadow-mode policy decisions online, measuring action
 * agreement rate, Jensen-Shannon divergence, and max probability shift.
 */
public final class ShadowModeComparator {

    private int totalDecisions;
    private int exactAgreements;
    private double jsDivergenceSum;
    private double maxProbShift;

    public void record(double[] primaryProbs, double[] shadowProbs) {
        if (primaryProbs.length != shadowProbs.length || primaryProbs.length == 0) {
            throw new IllegalArgumentException("Probability vectors must have equal non-zero length");
        }
        totalDecisions++;
        if (argmax(primaryProbs) == argmax(shadowProbs)) {
            exactAgreements++;
        }
        double js = jensenShannon(primaryProbs, shadowProbs);
        jsDivergenceSum += js;
        for (int i = 0; i < primaryProbs.length; i++) {
            double shift = Math.abs(primaryProbs[i] - shadowProbs[i]);
            if (shift > maxProbShift) {
                maxProbShift = shift;
            }
        }
    }

    public int totalDecisions() {
        return totalDecisions;
    }

    public double agreementRate() {
        return totalDecisions > 0 ? (double) exactAgreements / totalDecisions : 0.0;
    }

    public double meanJsDivergence() {
        return totalDecisions > 0 ? jsDivergenceSum / totalDecisions : 0.0;
    }

    public double maxProbabilityShift() {
        return maxProbShift;
    }

    private static int argmax(double[] v) {
        int best = 0;
        for (int i = 1; i < v.length; i++) {
            if (v[i] > v[best]) best = i;
        }
        return best;
    }

    private static double jensenShannon(double[] p, double[] q) {
        double klP = 0.0;
        double klQ = 0.0;
        for (int i = 0; i < p.length; i++) {
            double pi = Math.max(0.0, p[i]);
            double qi = Math.max(0.0, q[i]);
            double m = 0.5 * (pi + qi);
            if (pi > 1e-15 && m > 1e-15) klP += pi * Math.log(pi / m);
            if (qi > 1e-15 && m > 1e-15) klQ += qi * Math.log(qi / m);
        }
        return 0.5 * (klP + klQ);
    }
}
