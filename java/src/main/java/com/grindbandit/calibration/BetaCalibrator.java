package com.grindbandit.calibration;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Three-parameter Beta probability calibration (Kull et al. 2017):
 * logit(p_cal) = a * log(p) - b * log(1 - p) + c.
 */
public final class BetaCalibrator {

    private static final double EPS = 1e-12;
    private double a = 1.0;
    private double b = 1.0;
    private double c = 0.0;
    private boolean fitted;

    public BetaCalibrator() {
    }

    public BetaCalibrator fit(double[] probs, double[] labels, double learningRate, int epochs, double l2) {
        MathGuards.requireSameLength(probs, labels, "probs", "labels");
        MathGuards.requirePositive(learningRate, "learningRate");
        MathGuards.requirePositiveInt(epochs, "epochs");
        MathGuards.requireNonNegative(l2, "l2");
        int n = probs.length;
        double[] lp = new double[n];
        double[] l1mp = new double[n];
        for (int i = 0; i < n; i++) {
            double p = MathGuards.clamp(MathGuards.requireProbability(probs[i], "probs[" + i + "]"), EPS, 1.0 - EPS);
            MathGuards.requireBinaryOutcome(labels[i], "labels[" + i + "]");
            lp[i] = Math.log(p);
            l1mp[i] = -Math.log(1.0 - p);
        }

        double paramA = 1.0;
        double paramB = 1.0;
        double paramC = 0.0;
        double invN = 1.0 / n;
        for (int e = 0; e < epochs; e++) {
            double gA = 0.0;
            double gB = 0.0;
            double gC = 0.0;
            for (int i = 0; i < n; i++) {
                double z = paramA * lp[i] + paramB * l1mp[i] + paramC;
                double pred = SpecialFunctions.sigmoid(z);
                double err = pred - labels[i];
                gA += err * lp[i];
                gB += err * l1mp[i];
                gC += err;
            }
            gA = gA * invN + l2 * (paramA - 1.0);
            gB = gB * invN + l2 * (paramB - 1.0);
            gC = gC * invN;
            paramA = Math.max(0.0, paramA - learningRate * gA);
            paramB = Math.max(0.0, paramB - learningRate * gB);
            paramC -= learningRate * gC;
        }
        this.a = paramA;
        this.b = paramB;
        this.c = paramC;
        this.fitted = true;
        return this;
    }

    public double predict(double prob) {
        ensureFitted();
        double p = MathGuards.clamp(MathGuards.requireProbability(prob, "prob"), EPS, 1.0 - EPS);
        double z = a * Math.log(p) - b * Math.log(1.0 - p) + c;
        return SpecialFunctions.sigmoid(z);
    }

    public double[] predict(double[] probs) {
        ensureFitted();
        double[] out = new double[probs.length];
        for (int i = 0; i < probs.length; i++) {
            out[i] = predict(probs[i]);
        }
        return out;
    }

    public double paramA() {
        ensureFitted();
        return a;
    }

    public double paramB() {
        ensureFitted();
        return b;
    }

    public double paramC() {
        ensureFitted();
        return c;
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("BetaCalibrator has not been fitted");
        }
    }
}
