package com.grindbandit.causal;

/**
 * Rosenbaum and Manski sensitivity bounds for assessing robustness of causal
 * effect estimates to unobserved confounding.
 */
public final class SensitivityBounds {

    public static final class BoundResult {
        public final double gamma;
        public final double lowerBound;
        public final double upperBound;

        public BoundResult(double gamma, double lowerBound, double upperBound) {
            this.gamma = gamma;
            this.lowerBound = lowerBound;
            this.upperBound = upperBound;
        }

        public boolean crossesZero() {
            return lowerBound <= 0.0 && upperBound >= 0.0;
        }
    }

    private SensitivityBounds() {}

    public static BoundResult manskiBounds(
            double[] outcome, int[] treatment, double yMin, double yMax) {
        int n = outcome.length;
        double sumT = 0.0;
        double sumC = 0.0;
        int nT = 0;
        int nC = 0;
        for (int i = 0; i < n; i++) {
            if (treatment[i] == 1) {
                sumT += outcome[i];
                nT++;
            } else {
                sumC += outcome[i];
                nC++;
            }
        }
        double pT = (double) nT / n;
        double pC = (double) nC / n;
        double eY1T = nT > 0 ? sumT / nT : yMin;
        double eY0C = nC > 0 ? sumC / nC : yMax;

        double y1Lower = pT * eY1T + pC * yMin;
        double y1Upper = pT * eY1T + pC * yMax;
        double y0Lower = pC * eY0C + pT * yMin;
        double y0Upper = pC * eY0C + pT * yMax;

        return new BoundResult(Double.POSITIVE_INFINITY, y1Lower - y0Upper, y1Upper - y0Lower);
    }

    public static BoundResult tanMarginalSensitivity(
            double[] outcomes, double[] propensities, int[] treatment, double gamma) {
        if (gamma < 1.0) {
            throw new IllegalArgumentException("gamma must be >= 1.0");
        }
        int n = outcomes.length;
        double lowNum = 0.0;
        double highNum = 0.0;
        double lowDen = 0.0;
        double highDen = 0.0;

        for (int i = 0; i < n; i++) {
            if (treatment[i] != 1) continue;
            double e = Math.max(1e-6, Math.min(1.0 - 1e-6, propensities[i]));
            double base = 1.0 / e;
            double wLow = 1.0 + (base - 1.0) / gamma;
            double wHigh = 1.0 + (base - 1.0) * gamma;
            lowNum += wLow * outcomes[i];
            lowDen += wLow;
            highNum += wHigh * outcomes[i];
            highDen += wHigh;
        }
        double lower = lowDen > 0.0 ? lowNum / lowDen : 0.0;
        double upper = highDen > 0.0 ? highNum / highDen : 0.0;
        return new BoundResult(gamma, Math.min(lower, upper), Math.max(lower, upper));
    }

    public static double eValue(double riskRatio) {
        if (riskRatio <= 0.0) {
            throw new IllegalArgumentException("riskRatio must be positive");
        }
        double rr = riskRatio >= 1.0 ? riskRatio : 1.0 / riskRatio;
        return rr + Math.sqrt(rr * (rr - 1.0));
    }
}
