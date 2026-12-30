package com.grindbandit.policy.guards;

/**
 * Runtime safety constraint guard that validates action distributions against
 * minimum exploration floors, maximum arm concentrations, and NaN/Inf bounds.
 */
public final class SafetyConstraintGuard {

    private final double minExplorationFloor;
    private final double maxSingleArmProb;
    private final double probabilityTolerance;

    public SafetyConstraintGuard(
            double minExplorationFloor, double maxSingleArmProb, double probabilityTolerance) {
        this.minExplorationFloor = minExplorationFloor;
        this.maxSingleArmProb = maxSingleArmProb;
        this.probabilityTolerance = probabilityTolerance;
    }

    public boolean isValid(double[] probs) {
        if (probs == null || probs.length == 0) {
            return false;
        }
        double sum = 0.0;
        for (double p : probs) {
            if (!Double.isFinite(p) || p < 0.0 || p > 1.0) {
                return false;
            }
            if (p < minExplorationFloor - probabilityTolerance) {
                return false;
            }
            if (p > maxSingleArmProb + probabilityTolerance) {
                return false;
            }
            sum += p;
        }
        return Math.abs(sum - 1.0) <= probabilityTolerance;
    }

    public double[] enforce(double[] probs) {
        int k = probs.length;
        double[] out = new double[k];
        double sum = 0.0;
        for (int i = 0; i < k; i++) {
            double v = Double.isFinite(probs[i]) ? Math.max(0.0, probs[i]) : 0.0;
            out[i] = v;
            sum += v;
        }
        if (sum <= 0.0) {
            double uni = 1.0 / k;
            for (int i = 0; i < k; i++) out[i] = uni;
            return out;
        }
        for (int i = 0; i < k; i++) out[i] /= sum;

        double effectiveFloor = Math.min(minExplorationFloor, 1.0 / k);
        double residual = 1.0 - k * effectiveFloor;
        for (int i = 0; i < k; i++) {
            out[i] = effectiveFloor + out[i] * residual;
        }
        if (maxSingleArmProb < 1.0 && maxSingleArmProb * k >= 1.0) {
            for (int iter = 0; iter < 5; iter++) {
                double excess = 0.0;
                int freeCount = 0;
                for (int i = 0; i < k; i++) {
                    if (out[i] > maxSingleArmProb) {
                        excess += out[i] - maxSingleArmProb;
                        out[i] = maxSingleArmProb;
                    } else if (out[i] >= effectiveFloor - 1e-12) {
                        freeCount++;
                    }
                }
                if (excess <= 1e-12 || freeCount == 0) break;
                double add = excess / freeCount;
                for (int i = 0; i < k; i++) {
                    if (out[i] < maxSingleArmProb && out[i] >= effectiveFloor - 1e-12) {
                        out[i] += add;
                    }
                }
            }
        }
        return out;
    }
}
