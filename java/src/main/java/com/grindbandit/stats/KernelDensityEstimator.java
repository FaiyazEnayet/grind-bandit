package com.grindbandit.stats;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * 1D Kernel Density Estimator with Gaussian and Epanechnikov kernels and
 * Silverman's rule-of-thumb bandwidth selection.
 */
public final class KernelDensityEstimator {

    public enum Kernel {
        GAUSSIAN,
        EPANECHNIKOV,
        UNIFORM,
        TRIANGULAR
    }

    private final double[] samples;
    private final double bandwidth;
    private final Kernel kernel;

    public KernelDensityEstimator(double[] samples) {
        this(samples, silvermanBandwidth(samples), Kernel.GAUSSIAN);
    }

    public KernelDensityEstimator(double[] samples, double bandwidth, Kernel kernel) {
        MathGuards.requireNonEmpty(samples, "samples");
        MathGuards.requireFiniteVector(samples, "samples");
        MathGuards.requirePositive(bandwidth, "bandwidth");
        MathGuards.requireNonNull(kernel, "kernel");
        this.samples = samples.clone();
        this.bandwidth = bandwidth;
        this.kernel = kernel;
    }

    public static double silvermanBandwidth(double[] samples) {
        MathGuards.requireNonEmpty(samples, "samples");
        if (samples.length == 1) {
            return 1.0;
        }
        double sd = DescriptiveStats.sampleStdDev(samples);
        double iqr = DescriptiveStats.iqr(samples);
        double scale = iqr > 0.0 ? Math.min(sd, iqr / 1.34) : sd;
        if (scale <= 1e-12) {
            return 1e-3;
        }
        return 0.9 * scale * Math.pow(samples.length, -0.2);
    }

    public double density(double x) {
        MathGuards.requireFinite(x, "x");
        double sum = 0.0;
        for (double xi : samples) {
            sum += kernelValue((x - xi) / bandwidth);
        }
        return sum / (samples.length * bandwidth);
    }

    public double[] densityGrid(double[] grid) {
        MathGuards.requireNonEmpty(grid, "grid");
        double[] out = new double[grid.length];
        for (int i = 0; i < grid.length; i++) {
            out[i] = density(grid[i]);
        }
        return out;
    }

    public double cdf(double x) {
        MathGuards.requireFinite(x, "x");
        double sum = 0.0;
        for (double xi : samples) {
            sum += kernelCdf((x - xi) / bandwidth);
        }
        return MathGuards.clamp(sum / samples.length, 0.0, 1.0);
    }

    public double[] uniformGrid(int numPoints, double paddingSigmas) {
        MathGuards.requireAtLeast(numPoints, 2, "numPoints");
        MathGuards.requireNonNegative(paddingSigmas, "paddingSigmas");
        double lo = Double.POSITIVE_INFINITY;
        double hi = Double.NEGATIVE_INFINITY;
        for (double v : samples) {
            lo = Math.min(lo, v);
            hi = Math.max(hi, v);
        }
        lo -= paddingSigmas * bandwidth;
        hi += paddingSigmas * bandwidth;
        double step = (hi - lo) / (numPoints - 1);
        double[] grid = new double[numPoints];
        for (int i = 0; i < numPoints; i++) {
            grid[i] = lo + i * step;
        }
        return grid;
    }

    public double bandwidth() {
        return bandwidth;
    }

    public Kernel kernel() {
        return kernel;
    }

    private double kernelValue(double u) {
        return switch (kernel) {
            case GAUSSIAN -> SpecialFunctions.normPdf(u);
            case EPANECHNIKOV -> Math.abs(u) <= 1.0 ? 0.75 * (1.0 - u * u) : 0.0;
            case UNIFORM -> Math.abs(u) <= 1.0 ? 0.5 : 0.0;
            case TRIANGULAR -> Math.abs(u) <= 1.0 ? (1.0 - Math.abs(u)) : 0.0;
        };
    }

    private double kernelCdf(double u) {
        return switch (kernel) {
            case GAUSSIAN -> SpecialFunctions.normCdf(u);
            case EPANECHNIKOV -> {
                if (u <= -1.0) yield 0.0;
                if (u >= 1.0) yield 1.0;
                yield 0.5 + 0.75 * (u - (u * u * u) / 3.0);
            }
            case UNIFORM -> {
                if (u <= -1.0) yield 0.0;
                if (u >= 1.0) yield 1.0;
                yield 0.5 * (u + 1.0);
            }
            case TRIANGULAR -> {
                if (u <= -1.0) yield 0.0;
                if (u >= 1.0) yield 1.0;
                if (u < 0.0) yield 0.5 * (u + 1.0) * (u + 1.0);
                yield 1.0 - 0.5 * (1.0 - u) * (1.0 - u);
            }
        };
    }
}
