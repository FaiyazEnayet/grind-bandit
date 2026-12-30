package com.grindbandit.math.special;

/**
 * Discrete spectral and orthogonal transforms: radix-2 Cooley-Tukey FFT,
 * inverse FFT, power spectrum, and Discrete Cosine Transform (DCT-II).
 */
public final class DiscreteTransforms {

    private DiscreteTransforms() {}

    public static void fft(double[] real, double[] imag, boolean inverse) {
        int n = real.length;
        if (n <= 1) return;
        if ((n & (n - 1)) != 0) {
            throw new IllegalArgumentException("FFT length must be a power of 2");
        }

        int bits = Integer.numberOfTrailingZeros(n);
        for (int i = 0; i < n; i++) {
            int j = Integer.reverse(i) >>> (32 - bits);
            if (j > i) {
                double tr = real[i];
                real[i] = real[j];
                real[j] = tr;
                double ti = imag[i];
                imag[i] = imag[j];
                imag[j] = ti;
            }
        }

        double sign = inverse ? 2.0 * Math.PI : -2.0 * Math.PI;
        for (int size = 2; size <= n; size <<= 1) {
            int half = size >>> 1;
            double angleStep = sign / size;
            for (int start = 0; start < n; start += size) {
                for (int k = 0; k < half; k++) {
                    double angle = angleStep * k;
                    double wr = Math.cos(angle);
                    double wi = Math.sin(angle);
                    int i1 = start + k;
                    int i2 = i1 + half;
                    double tr = wr * real[i2] - wi * imag[i2];
                    double ti = wr * imag[i2] + wi * real[i2];
                    real[i2] = real[i1] - tr;
                    imag[i2] = imag[i1] - ti;
                    real[i1] += tr;
                    imag[i1] += ti;
                }
            }
        }

        if (inverse) {
            for (int i = 0; i < n; i++) {
                real[i] /= n;
                imag[i] /= n;
            }
        }
    }

    public static double[] powerSpectrum(double[] signal) {
        int n = signal.length;
        int p2 = 1;
        while (p2 < n) p2 <<= 1;
        double[] re = new double[p2];
        double[] im = new double[p2];
        System.arraycopy(signal, 0, re, 0, n);
        fft(re, im, false);
        double[] power = new double[p2 / 2 + 1];
        for (int i = 0; i < power.length; i++) {
            power[i] = (re[i] * re[i] + im[i] * im[i]) / p2;
        }
        return power;
    }

    public static double[] dctType2(double[] signal) {
        int n = signal.length;
        double[] out = new double[n];
        double factor = Math.PI / n;
        for (int k = 0; k < n; k++) {
            double sum = 0.0;
            for (int i = 0; i < n; i++) {
                sum += signal[i] * Math.cos(factor * (i + 0.5) * k);
            }
            out[k] = sum * 2.0;
        }
        return out;
    }
}
