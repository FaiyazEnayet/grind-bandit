package com.grindbandit.calibration;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Non-parametric isotonic regression probability calibrator implemented with
 * the Pool Adjacent Violators (PAV) algorithm for binary outcomes.
 */
public final class IsotonicCalibrator {

    private record Block(double sumY, double sumW, double minX, double maxX) {
        double value() {
            return sumY / sumW;
        }
    }

    private double[] knotsX = new double[0];
    private double[] knotsY = new double[0];
    private boolean fitted;

    public IsotonicCalibrator() {
    }

    public IsotonicCalibrator fit(double[] scores, double[] labels) {
        double[] weights = new double[scores.length];
        Arrays.fill(weights, 1.0);
        return fit(scores, labels, weights);
    }

    public IsotonicCalibrator fit(double[] scores, double[] labels, double[] weights) {
        MathGuards.requireSameLength(scores, labels, "scores", "labels");
        MathGuards.requireSameLength(scores, weights, "scores", "weights");
        int n = scores.length;
        if (n == 0) {
            throw new IllegalArgumentException("scores must not be empty");
        }
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            MathGuards.requireFinite(scores[i], "scores[" + i + "]");
            MathGuards.requireBinaryOutcome(labels[i], "labels[" + i + "]");
            MathGuards.requirePositive(weights[i], "weights[" + i + "]");
            order[i] = i;
        }
        Arrays.sort(order, (i, j) -> {
            int cmp = Double.compare(scores[i], scores[j]);
            return cmp != 0 ? cmp : Double.compare(labels[i], labels[j]);
        });

        List<Block> blocks = new ArrayList<>();
        for (int idx : order) {
            double x = scores[idx];
            double y = labels[idx];
            double w = weights[idx];
            blocks.add(new Block(y * w, w, x, x));
            while (blocks.size() >= 2) {
                Block prev = blocks.get(blocks.size() - 2);
                Block curr = blocks.get(blocks.size() - 1);
                if (prev.value() > curr.value()) {
                    Block merged = new Block(
                            prev.sumY() + curr.sumY(),
                            prev.sumW() + curr.sumW(),
                            prev.minX(),
                            curr.maxX());
                    blocks.remove(blocks.size() - 1);
                    blocks.set(blocks.size() - 1, merged);
                } else {
                    break;
                }
            }
        }

        List<Double> xs = new ArrayList<>(blocks.size() * 2);
        List<Double> ys = new ArrayList<>(blocks.size() * 2);
        for (Block b : blocks) {
            double val = MathGuards.clamp(b.value(), 0.0, 1.0);
            if (xs.isEmpty() || b.minX() > xs.get(xs.size() - 1)) {
                xs.add(b.minX());
                ys.add(val);
            }
            if (b.maxX() > b.minX()) {
                xs.add(b.maxX());
                ys.add(val);
            }
        }
        knotsX = new double[xs.size()];
        knotsY = new double[ys.size()];
        for (int i = 0; i < xs.size(); i++) {
            knotsX[i] = xs.get(i);
            knotsY[i] = ys.get(i);
        }
        fitted = true;
        return this;
    }

    public double predict(double score) {
        ensureFitted();
        MathGuards.requireFinite(score, "score");
        if (score <= knotsX[0]) {
            return knotsY[0];
        }
        int last = knotsX.length - 1;
        if (score >= knotsX[last]) {
            return knotsY[last];
        }
        int pos = Arrays.binarySearch(knotsX, score);
        if (pos >= 0) {
            return knotsY[pos];
        }
        int hi = -pos - 1;
        int lo = hi - 1;
        double span = knotsX[hi] - knotsX[lo];
        if (span <= 1e-15) {
            return 0.5 * (knotsY[lo] + knotsY[hi]);
        }
        double t = (score - knotsX[lo]) / span;
        return MathGuards.clamp(knotsY[lo] + t * (knotsY[hi] - knotsY[lo]), 0.0, 1.0);
    }

    public double[] predict(double[] scores) {
        ensureFitted();
        MathGuards.requireNonNull(scores, "scores");
        double[] out = new double[scores.length];
        for (int i = 0; i < scores.length; i++) {
            out[i] = predict(scores[i]);
        }
        return out;
    }

    public int knotCount() {
        ensureFitted();
        return knotsX.length;
    }

    public double[] knotsX() {
        ensureFitted();
        return knotsX.clone();
    }

    public double[] knotsY() {
        ensureFitted();
        return knotsY.clone();
    }

    private void ensureFitted() {
        if (!fitted) {
            throw new IllegalStateException("IsotonicCalibrator has not been fitted");
        }
    }
}
