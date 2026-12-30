package com.grindbandit.metrics;

import com.grindbandit.math.MathGuards;

/**
 * Online bandit regret, reward, and optimality-gap diagnostics.
 */
public final class RegretMetrics {

    public record RegretSummary(
            double totalReward,
            double totalOptimalReward,
            double cumulativeRegret,
            double meanRegret,
            double normalizedRegret,
            double optimalActionRate,
            double finalStepRegret,
            int horizon) {
    }

    private RegretMetrics() {
    }

    public static RegretSummary evaluate(double[] rewards, double[] optimalRewards) {
        MathGuards.requireSameLength(rewards, optimalRewards, "rewards", "optimalRewards");
        int n = rewards.length;
        double totR = 0.0;
        double totOpt = 0.0;
        int optimalHits = 0;
        for (int i = 0; i < n; i++) {
            double r = MathGuards.requireFinite(rewards[i], "rewards[" + i + "]");
            double o = MathGuards.requireFinite(optimalRewards[i], "optimalRewards[" + i + "]");
            totR += r;
            totOpt += o;
            if (o - r <= 1e-12) {
                optimalHits++;
            }
        }
        double cumRegret = totOpt - totR;
        double normRegret = Math.abs(totOpt) > 1e-12 ? cumRegret / totOpt : 0.0;
        return new RegretSummary(
                totR,
                totOpt,
                cumRegret,
                cumRegret / n,
                normRegret,
                (double) optimalHits / n,
                optimalRewards[n - 1] - rewards[n - 1],
                n);
    }

    public static double[] cumulativeRegretCurve(double[] rewards, double[] optimalRewards) {
        MathGuards.requireSameLength(rewards, optimalRewards, "rewards", "optimalRewards");
        double[] curve = new double[rewards.length];
        double running = 0.0;
        for (int i = 0; i < rewards.length; i++) {
            running += optimalRewards[i] - rewards[i];
            curve[i] = running;
        }
        return curve;
    }
}
