package com.grindbandit.calibration.posthoc;

/**
 * Multi-class vector scaling calibration transforming logits z_k via per-class
 * scale and bias parameters: z'_k = w_k * z_k + b_k followed by softmax.
 */
public final class VectorScaling {

    private final int numClasses;
    private final double[] scales;
    private final double[] biases;

    public VectorScaling(int numClasses) {
        this.numClasses = numClasses;
        this.scales = new double[numClasses];
        this.biases = new double[numClasses];
        for (int k = 0; k < numClasses; k++) scales[k] = 1.0;
    }

    public void fit(double[][] logits, int[] labels, double lr, int epochs, double l2) {
        int n = logits.length;
        for (int ep = 0; ep < epochs; ep++) {
            double[] gw = new double[numClasses];
            double[] gb = new double[numClasses];
            for (int i = 0; i < n; i++) {
                double[] probs = predict(logits[i]);
                for (int k = 0; k < numClasses; k++) {
                    double target = labels[i] == k ? 1.0 : 0.0;
                    double err = probs[k] - target;
                    gw[k] += err * logits[i][k];
                    gb[k] += err;
                }
            }
            for (int k = 0; k < numClasses; k++) {
                scales[k] -= lr * (gw[k] / n + l2 * (scales[k] - 1.0));
                biases[k] -= lr * (gb[k] / n);
            }
        }
    }

    public double[] predict(double[] logit) {
        double[] scaled = new double[numClasses];
        double max = Double.NEGATIVE_INFINITY;
        for (int k = 0; k < numClasses; k++) {
            scaled[k] = scales[k] * logit[k] + biases[k];
            if (scaled[k] > max) max = scaled[k];
        }
        double sum = 0.0;
        for (int k = 0; k < numClasses; k++) {
            scaled[k] = Math.exp(scaled[k] - max);
            sum += scaled[k];
        }
        for (int k = 0; k < numClasses; k++) scaled[k] /= sum;
        return scaled;
    }

    public double[] scales() { return scales.clone(); }
    public double[] biases() { return biases.clone(); }
}
