package com.grindbandit.calibration.posthoc;

/**
 * Three-parameter Beta calibration model:
 * p = sigmoid(a * ln(s) - b * ln(1 - s) + c).
 */
public final class BetaCalibration {

    private double a = 1.0;
    private double b = 1.0;
    private double c = 0.0;

    public void fit(double[] probs, double[] labels, double lr, int epochs) {
        int n = probs.length;
        if (n == 0 || labels.length != n) {
            throw new IllegalArgumentException("Probabilities and labels must match and be non-empty");
        }
        double pa = 1.0;
        double pb = 1.0;
        double pc = 0.0;
        for (int ep = 0; ep < epochs; ep++) {
            double ga = 0.0;
            double gb = 0.0;
            double gc = 0.0;
            for (int i = 0; i < n; i++) {
                double s = Math.max(1e-6, Math.min(1.0 - 1e-6, probs[i]));
                double ls = Math.log(s);
                double l1s = -Math.log(1.0 - s);
                double p = sigmoid(pa * ls + pb * l1s + pc);
                double err = p - labels[i];
                ga += err * ls;
                gb += err * l1s;
                gc += err;
            }
            pa = Math.max(0.0, pa - lr * (ga / n));
            pb = Math.max(0.0, pb - lr * (gb / n));
            pc -= lr * (gc / n);
        }
        this.a = pa;
        this.b = pb;
        this.c = pc;
    }

    public double predict(double prob) {
        double s = Math.max(1e-6, Math.min(1.0 - 1e-6, prob));
        return sigmoid(a * Math.log(s) - b * Math.log(1.0 - s) + c);
    }

    public double paramA() { return a; }
    public double paramB() { return b; }
    public double paramC() { return c; }

    private static double sigmoid(double z) {
        return z >= 0.0 ? 1.0 / (1.0 + Math.exp(-z)) : Math.exp(z) / (1.0 + Math.exp(z));
    }
}
