package com.grindbandit.streaming;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Adaptive Windowing (ADWIN, Bifet and Gavalda 2007) drift detector maintaining
 * a variable-length window of recent observations and shrinking when a
 * statistically significant mean shift is detected.
 */
public final class AdwinDetector {

    private final double delta;
    private final int maxWindow;
    private final List<Double> window = new ArrayList<>();
    private double totalSum;
    private int driftEvents;

    public AdwinDetector(double delta, int maxWindow) {
        this.delta = MathGuards.requireOpenInterval(delta, 0.0, 1.0, "delta");
        this.maxWindow = MathGuards.requireAtLeast(maxWindow, 10, "maxWindow");
    }

    public boolean add(double value) {
        MathGuards.requireFinite(value, "value");
        window.add(value);
        totalSum += value;
        while (window.size() > maxWindow) {
            totalSum -= window.remove(0);
        }
        boolean drifted = detectAndShrink();
        if (drifted) {
            driftEvents++;
        }
        return drifted;
    }

    private boolean detectAndShrink() {
        int n = window.size();
        if (n < 10) {
            return false;
        }
        double sum0 = 0.0;
        for (int split = 1; split < n; split++) {
            sum0 += window.get(split - 1);
            int n0 = split;
            int n1 = n - split;
            if (n0 < 5 || n1 < 5) {
                continue;
            }
            double mean0 = sum0 / n0;
            double mean1 = (totalSum - sum0) / n1;
            double m = 1.0 / ((1.0 / n0) + (1.0 / n1));
            double deltaPrime = delta / Math.max(1.0, n);
            double epsCut = Math.sqrt((1.0 / (2.0 * m)) * Math.log(4.0 / deltaPrime));
            if (Math.abs(mean0 - mean1) >= epsCut) {
                for (int k = 0; k < split; k++) {
                    totalSum -= window.remove(0);
                }
                return true;
            }
        }
        return false;
    }

    public int windowSize() {
        return window.size();
    }

    public double windowMean() {
        return window.isEmpty() ? Double.NaN : totalSum / window.size();
    }

    public int driftEvents() {
        return driftEvents;
    }
}
