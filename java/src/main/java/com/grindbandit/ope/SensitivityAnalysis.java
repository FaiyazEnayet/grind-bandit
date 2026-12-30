package com.grindbandit.ope;

import com.grindbandit.math.MathGuards;

/**
 * Unobserved-confounding sensitivity analysis bounds for off-policy evaluation
 * under the marginal sensitivity model (MSM) parametrized by Gamma >= 1.
 */
public final class SensitivityAnalysis {

    public record SensitivityBound(
            double gamma,
            double lowerBound,
            double upperBound,
            double nominalEstimate,
            double width) {
    }

    private SensitivityAnalysis() {
    }

    /**
     * Computes sharp MSM lower and upper bounds on the IPS value estimate when the
     * true propensity odds ratio may differ from the logged propensity by up to Gamma.
     */
    public static SensitivityBound msmBounds(
            double[] loggingProps,
            double[] targetProps,
            double[] rewards,
            double gamma) {
        MathGuards.requireSameLength(loggingProps, targetProps, "loggingProps", "targetProps");
        MathGuards.requireSameLength(loggingProps, rewards, "loggingProps", "rewards");
        MathGuards.requireAtLeast((int) Math.floor(gamma), 1, "gamma");
        if (gamma < 1.0) {
            throw new IllegalArgumentException("gamma must be >= 1.0");
        }
        int n = rewards.length;
        double nom = 0.0;
        double loSum = 0.0;
        double hiSum = 0.0;
        for (int i = 0; i < n; i++) {
            double lp = MathGuards.requireOpenUnitLeft(loggingProps[i], "loggingProps[" + i + "]");
            double tp = MathGuards.requireProbability(targetProps[i], "targetProps[" + i + "]");
            double r = MathGuards.requireFinite(rewards[i], "rewards[" + i + "]");
            double wNom = tp / lp;
            // Odds-ratio shift bounds: 1/Gamma <= (1 - e')/e' * e/(1 - e) <= Gamma
            double wLo = tp * (1.0 + (1.0 - lp) / (lp * gamma));
            double wHi = tp * (1.0 + gamma * (1.0 - lp) / lp);
            nom += wNom * r;
            if (r >= 0.0) {
                loSum += wLo * r;
                hiSum += wHi * r;
            } else {
                loSum += wHi * r;
                hiSum += wLo * r;
            }
        }
        double lower = loSum / n;
        double upper = hiSum / n;
        return new SensitivityBound(gamma, lower, upper, nom / n, upper - lower);
    }

    public static SensitivityBound[] sensitivityCurve(
            double[] loggingProps,
            double[] targetProps,
            double[] rewards,
            double[] gammas) {
        MathGuards.requireNonEmpty(gammas, "gammas");
        SensitivityBound[] curve = new SensitivityBound[gammas.length];
        for (int i = 0; i < gammas.length; i++) {
            curve[i] = msmBounds(loggingProps, targetProps, rewards, gammas[i]);
        }
        return curve;
    }

    /**
     * Finds the smallest Gamma in [1.0, maxGamma] at which the lower bound crosses threshold.
     */
    public static double breakdownGamma(
            double[] loggingProps,
            double[] targetProps,
            double[] rewards,
            double threshold,
            double maxGamma) {
        if (maxGamma < 1.0) {
            throw new IllegalArgumentException("maxGamma must be >= 1.0");
        }
        if (msmBounds(loggingProps, targetProps, rewards, 1.0).lowerBound() <= threshold) {
            return 1.0;
        }
        if (msmBounds(loggingProps, targetProps, rewards, maxGamma).lowerBound() > threshold) {
            return maxGamma;
        }
        double lo = 1.0;
        double hi = maxGamma;
        for (int it = 0; it < 60; it++) {
            double mid = 0.5 * (lo + hi);
            if (msmBounds(loggingProps, targetProps, rewards, mid).lowerBound() > threshold) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return 0.5 * (lo + hi);
    }
}
