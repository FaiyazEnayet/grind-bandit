package com.grindbandit.signal;

import java.util.Arrays;

/**
 * Deterministic 1D signal smoothing and outlier filtering primitives:
 * moving average, EWMA, Hampel median filter, and Gaussian smoothing kernel.
 */
public final class SignalFilters {

    private SignalFilters() {}

    public static double[] simpleMovingAverage(double[] series, int window) {
        int w = Math.max(1, window);
        int n = series.length;
        double[] out = new double[n];
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            sum += series[i];
            if (i >= w) sum -= series[i - w];
            int denom = Math.min(i + 1, w);
            out[i] = sum / denom;
        }
        return out;
    }

    public static double[] ewma(double[] series, double alpha) {
        int n = series.length;
        double[] out = new double[n];
        if (n == 0) return out;
        double a = Math.max(0.0, Math.min(1.0, alpha));
        out[0] = series[0];
        for (int i = 1; i < n; i++) {
            out[i] = a * series[i] + (1.0 - a) * out[i - 1];
        }
        return out;
    }

    public static double[] hampelFilter(double[] series, int halfWindow, double nSigmas) {
        int n = series.length;
        double[] out = series.clone();
        for (int i = 0; i < n; i++) {
            int lo = Math.max(0, i - halfWindow);
            int hi = Math.min(n - 1, i + halfWindow);
            int len = hi - lo + 1;
            double[] win = new double[len];
            System.arraycopy(series, lo, win, 0, len);
            Arrays.sort(win);
            double med = len % 2 == 1 ? win[len / 2] : 0.5 * (win[len / 2 - 1] + win[len / 2]);
            double[] devs = new double[len];
            for (int k = 0; k < len; k++) devs[k] = Math.abs(win[k] - med);
            Arrays.sort(devs);
            double mad = (len % 2 == 1 ? devs[len / 2] : 0.5 * (devs[len / 2 - 1] + devs[len / 2])) * 1.4826;
            if ((mad > 1e-12 && Math.abs(series[i] - med) > nSigmas * mad) || (mad <= 1e-12 && Math.abs(series[i] - med) > 1e-12)) {
                out[i] = med;
            }
        }
        return out;
    }

    public static double[] gaussianSmooth(double[] series, int radius, double sigma) {
        int n = series.length;
        int r = Math.max(1, radius);
        double[] kernel = new double[2 * r + 1];
        double kSum = 0.0;
        for (int i = -r; i <= r; i++) {
            double v = Math.exp(-0.5 * (i * i) / (sigma * sigma));
            kernel[i + r] = v;
            kSum += v;
        }
        for (int i = 0; i < kernel.length; i++) kernel[i] /= kSum;

        double[] out = new double[n];
        for (int i = 0; i < n; i++) {
            double acc = 0.0;
            double wSum = 0.0;
            for (int j = -r; j <= r; j++) {
                int idx = i + j;
                if (idx >= 0 && idx < n) {
                    acc += series[idx] * kernel[j + r];
                    wSum += kernel[j + r];
                }
            }
            out[i] = wSum > 0.0 ? acc / wSum : series[i];
        }
        return out;
    }
}
