package com.grindbandit.inference;

import com.grindbandit.math.MathGuards;

/**
 * Anytime-valid sequential inference for bounded rewards in [0, 1]:
 * empirical-Bernstein confidence sequence (Waudby-Smith and Ramdas 2024)
 * and betting-martingale e-process test.
 */
public final class AnytimeValidInference {

    public record ConfidenceInterval(
            int count,
            double mean,
            double lower,
            double upper,
            double radius) {
    }

    private AnytimeValidInference() {
    }

    /**
     * Computes a sequential (1 - alpha) empirical-Bernstein confidence sequence
     * valid simultaneously at all stopping times for observations in [0, 1].
     */
    public static ConfidenceInterval[] empiricalBernsteinSequence(double[] rewards, double alpha) {
        MathGuards.requireNonEmpty(rewards, "rewards");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        int n = rewards.length;
        ConfidenceInterval[] seq = new ConfidenceInterval[n];
        double runningSum = 0.0;
        double varSum = 0.0;
        double priorMean = 0.5;
        double c = 0.5;
        double logInvAlpha = Math.log(2.0 / alpha);

        for (int t = 0; t < n; t++) {
            double x = MathGuards.requireClosedInterval(rewards[t], 0.0, 1.0, "rewards[" + t + "]");
            int k = t + 1;
            double muHatPrev = t == 0 ? priorMean : (runningSum + priorMean) / (t + 1.0);
            double vHat = (varSum + 0.25) / (t + 1.0);
            double lam = Math.min(c, Math.sqrt((2.0 * logInvAlpha) / (k * Math.log(1.0 + k) * Math.max(vHat, 1e-4))));
            runningSum += x;
            varSum += (x - muHatPrev) * (x - muHatPrev);
            double mean = runningSum / k;
            double margin = (logInvAlpha + (lam * lam * varSum)) / Math.max(1e-12, lam * k);
            double lo = MathGuards.clamp(mean - margin, 0.0, 1.0);
            double hi = MathGuards.clamp(mean + margin, 0.0, 1.0);
            seq[t] = new ConfidenceInterval(k, mean, lo, hi, 0.5 * (hi - lo));
        }
        return seq;
    }

    /**
     * Computes a sequential betting e-process testing H0: E[X] <= nullMean for X in [0, 1].
     */
    public static double[] bettingEProcess(double[] rewards, double nullMean) {
        MathGuards.requireNonEmpty(rewards, "rewards");
        MathGuards.requireOpenInterval(nullMean, 0.0, 1.0, "nullMean");
        double[] wealth = new double[rewards.length];
        double current = 1.0;
        double runningMean = 0.5;
        for (int t = 0; t < rewards.length; t++) {
            double x = MathGuards.requireClosedInterval(rewards[t], 0.0, 1.0, "rewards[" + t + "]");
            double bet = MathGuards.clamp((runningMean - nullMean) / Math.max(0.05, nullMean * (1.0 - nullMean)), -0.5, 0.5);
            double factor = 1.0 + bet * (x - nullMean);
            current *= Math.max(1e-12, factor);
            wealth[t] = current;
            runningMean = (runningMean * (t + 1.0) + x) / (t + 2.0);
        }
        return wealth;
    }

    /**
     * Converts an e-process trajectory into an anytime-valid p-value sequence p_t = 1 / max_{s <= t} E_s.
     */
    public static double[] anytimePValues(double[] eProcess) {
        MathGuards.requireNonEmpty(eProcess, "eProcess");
        double[] pVals = new double[eProcess.length];
        double maxE = 1.0;
        for (int i = 0; i < eProcess.length; i++) {
            maxE = Math.max(maxE, eProcess[i]);
            pVals[i] = Math.min(1.0, 1.0 / maxE);
        }
        return pVals;
    }
}
