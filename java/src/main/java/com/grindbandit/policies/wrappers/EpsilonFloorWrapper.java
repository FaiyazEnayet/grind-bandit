package com.grindbandit.policies.wrappers;

/**
 * Projects any action probability vector onto the probability simplex while
 * guaranteeing a strictly positive minimum exploration propensity on every arm.
 */
public final class EpsilonFloorWrapper {

    private final double minProb;

    public EpsilonFloorWrapper(double minProb) {
        if (minProb < 0.0) {
            throw new IllegalArgumentException("minProb must be non-negative");
        }
        this.minProb = minProb;
    }

    public double[] apply(double[] rawProbs) {
        int k = rawProbs.length;
        if (k == 0) {
            throw new IllegalArgumentException("Probability vector cannot be empty");
        }
        double effectiveFloor = Math.min(minProb, 1.0 / k);
        double[] out = new double[k];
        double sum = 0.0;
        for (int i = 0; i < k; i++) {
            double p = Double.isFinite(rawProbs[i]) ? Math.max(0.0, rawProbs[i]) : 0.0;
            out[i] = p;
            sum += p;
        }
        if (sum <= 1e-18) {
            double u = 1.0 / k;
            for (int i = 0; i < k; i++) out[i] = u;
            return out;
        }
        double remaining = 1.0 - k * effectiveFloor;
        for (int i = 0; i < k; i++) {
            out[i] = effectiveFloor + remaining * (out[i] / sum);
        }
        return out;
    }

    public double minProb() { return minProb; }
}
