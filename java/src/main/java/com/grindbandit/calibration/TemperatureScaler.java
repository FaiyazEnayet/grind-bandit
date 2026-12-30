package com.grindbandit.calibration;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Post-hoc temperature scaling calibrator optimizing binary negative log-likelihood
 * over a scalar positive temperature T via golden-section search in log space.
 */
public final class TemperatureScaler {

    private double temperature = 1.0;
    private double logLossBefore = Double.NaN;
    private double logLossAfter = Double.NaN;
    private boolean fitted;

    public TemperatureScaler() {
    }

    public TemperatureScaler fit(double[] logits, double[] labels) {
        return fit(logits, labels, 0.05, 20.0);
    }

    public TemperatureScaler fit(double[] logits, double[] labels, double minTemp, double maxTemp) {
        MathGuards.requireSameLength(logits, labels, "logits", "labels");
        MathGuards.requirePositive(minTemp, "minTemp");
        MathGuards.requirePositive(maxTemp, "maxTemp");
        if (minTemp >= maxTemp) {
            throw new IllegalArgumentException("minTemp must be < maxTemp");
        }
        for (int i = 0; i < logits.length; i++) {
            MathGuards.requireFinite(logits[i], "logits[" + i + "]");
            MathGuards.requireBinaryOutcome(labels[i], "labels[" + i + "]");
        }

        logLossBefore = nll(logits, labels, 1.0);
        double a = Math.log(minTemp);
        double b = Math.log(maxTemp);
        double phi = (Math.sqrt(5.0) - 1.0) * 0.5;
        double c = b - phi * (b - a);
        double d = a + phi * (b - a);
        double fc = nll(logits, labels, Math.exp(c));
        double fd = nll(logits, labels, Math.exp(d));

        for (int iter = 0; iter < 80; iter++) {
            if (fc < fd) {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = nll(logits, labels, Math.exp(c));
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = nll(logits, labels, Math.exp(d));
            }
            if (Math.abs(b - a) < 1e-8) {
                break;
            }
        }
        temperature = Math.exp(0.5 * (a + b));
        logLossAfter = nll(logits, labels, temperature);
        fitted = true;
        return this;
    }

    public double predict(double logit) {
        ensureFitted();
        MathGuards.requireFinite(logit, "logit");
        return SpecialFunctions.sigmoid(logit / temperature);
    }

    public double[] predict(double[] logits) {
        ensureFitted();
        double[] out = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            out[i] = predict(logits[i]);
        }
        return out;
    }

    public double temperature() {
        ensureFitted();
        return temperature;
    }

    public double logLossBefore() {
        ensureFitted();
        return logLossBefore;
    }

    public double logLossAfter() {
        ensureFitted();
        return logLossAfter;
    }

    private static double nll(double[] logits, double[] labels, double temp) {
        double sum = 0.0;
        for (int i = 0; i < logits.length; i++) {
            double p = SpecialFunctions.sigmoid(logits[i] / temp);
            sum += SpecialFunctions.binaryCrossEntropy(p, labels[i], 1e-12);
        }
        return sum / logits.length;
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("TemperatureScaler has not been fitted");
        }
    }
}
