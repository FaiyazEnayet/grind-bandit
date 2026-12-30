package com.grindbandit.ml;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Pool Adjacent Violators Algorithm (PAVA) isotonic regression supporting
 * both non-decreasing and non-increasing monotonic fits with linear interpolation.
 */
public final class IsotonicRegressor {

    private static final class Block {
        double sumY;
        double sumW;
        double xMin;
        double xMax;

        Block(double x, double y, double w) {
            this.sumY = y * w;
            this.sumW = w;
            this.xMin = x;
            this.xMax = x;
        }

        double mean() {
            return sumY / Math.max(1e-12, sumW);
        }

        void merge(Block other) {
            this.sumY += other.sumY;
            this.sumW += other.sumW;
            this.xMax = Math.max(this.xMax, other.xMax);
        }
    }

    private final boolean increasing;
    private double[] knotX = new double[0];
    private double[] knotY = new double[0];

    public IsotonicRegressor(boolean increasing) {
        this.increasing = increasing;
    }

    public void fit(double[] x, double[] y) {
        double[] weights = new double[x.length];
        Arrays.fill(weights, 1.0);
        fit(x, y, weights);
    }

    public void fit(double[] x, double[] y, double[] weights) {
        int n = x.length;
        if (n == 0 || y.length != n || weights.length != n) {
            throw new IllegalArgumentException("Input arrays must be non-empty and of equal length");
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) order[i] = i;
        Arrays.sort(order, (a, b) -> {
            int cmp = Double.compare(x[a], x[b]);
            return cmp != 0 ? cmp : Integer.compare(a, b);
        });

        List<Block> blocks = new ArrayList<>();
        for (int idx : order) {
            double yi = increasing ? y[idx] : -y[idx];
            blocks.add(new Block(x[idx], yi, Math.max(1e-12, weights[idx])));
            while (blocks.size() >= 2) {
                Block prev = blocks.get(blocks.size() - 2);
                Block curr = blocks.get(blocks.size() - 1);
                if (prev.mean() > curr.mean()) {
                    prev.merge(curr);
                    blocks.remove(blocks.size() - 1);
                } else {
                    break;
                }
            }
        }

        List<Double> kx = new ArrayList<>();
        List<Double> ky = new ArrayList<>();
        for (Block b : blocks) {
            double val = increasing ? b.mean() : -b.mean();
            kx.add(b.xMin);
            ky.add(val);
            if (b.xMax > b.xMin) {
                kx.add(b.xMax);
                ky.add(val);
            }
        }
        this.knotX = new double[kx.size()];
        this.knotY = new double[ky.size()];
        for (int i = 0; i < kx.size(); i++) {
            this.knotX[i] = kx.get(i);
            this.knotY[i] = ky.get(i);
        }
    }

    public double predict(double x) {
        if (knotX.length == 0) return Double.NaN;
        if (x <= knotX[0]) return knotY[0];
        if (x >= knotX[knotX.length - 1]) return knotY[knotY.length - 1];
        int idx = Arrays.binarySearch(knotX, x);
        if (idx >= 0) return knotY[idx];
        int hi = -idx - 1;
        int lo = hi - 1;
        double span = knotX[hi] - knotX[lo];
        if (span <= 1e-15) return knotY[lo];
        double t = (x - knotX[lo]) / span;
        return knotY[lo] + t * (knotY[hi] - knotY[lo]);
    }
}
