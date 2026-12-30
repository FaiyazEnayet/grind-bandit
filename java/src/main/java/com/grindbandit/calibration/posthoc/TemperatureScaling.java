package com.grindbandit.calibration.posthoc;

/**
 * Post-hoc binary temperature scaling optimizing log-loss over a single scalar
 * temperature parameter T > 0 applied to raw logits.
 */
public final class TemperatureScaling {

    private double temperature = 1.0;

    public double fit(double[] logits, double[] labels) {
        if (logits.length != labels.length || logits.length == 0) {
            throw new IllegalArgumentException("Logits and labels must match and be non-empty");
        }
        double lo = 0.05;
        double hi = 20.0;
        double phi = 0.6180339887498949;
        double c = hi - phi * (hi - lo);
        double d = lo + phi * (hi - lo);
        double fc = nll(logits, labels, c);
        double fd = nll(logits, labels, d);
        for (int iter = 0; iter < 60; iter++) {
            if (fc < fd) {
                hi = d;
                d = c;
                fd = fc;
                c = hi - phi * (hi - lo);
                fc = nll(logits, labels, c);
            } else {
                lo = c;
                c = d;
                fc = fd;
                d = lo + phi * (hi - lo);
                fd = nll(logits, labels, d);
            }
        }
        this.temperature = 0.5 * (lo + hi);
        return this.temperature;
    }

    public double predict(double logit) {
        return sigmoid(logit / temperature);
    }

    public double[] predictBatch(double[] logits) {
        double[] out = new double[logits.length];
        for (int i = 0; i < logits.length; i++) out[i] = predict(logits[i]);
        return out;
    }

    public double temperature() { return temperature; }

    private static double nll(double[] logits, double[] labels, double t) {
        double loss = 0.0;
        for (int i = 0; i < logits.length; i++) {
            double p = Math.max(1e-12, Math.min(1.0 - 1e-12, sigmoid(logits[i] / t)));
            loss -= labels[i] * Math.log(p) + (1.0 - labels[i]) * Math.log(1.0 - p);
        }
        return loss / logits.length;
    }

    private static double sigmoid(double z) {
        if (z >= 0.0) {
            double e = Math.exp(-z);
            return 1.0 / (1.0 + e);
        } else {
            double e = Math.exp(z);
            return e / (1.0 + e);
        }
    }
}
