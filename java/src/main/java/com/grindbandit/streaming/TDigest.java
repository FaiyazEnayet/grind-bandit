package com.grindbandit.streaming;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Merging-centroid T-Digest sketch (Dunning and Ertl 2019) for accurate
 * tail-quantile estimation (p95, p99, p99.9) over importance weights and latencies.
 */
public final class TDigest {

    private static final class Centroid {
        double mean;
        double weight;

        Centroid(double mean, double weight) {
            this.mean = mean;
            this.weight = weight;
        }
    }

    private final double compression;
    private final int maxBuffer;
    private final List<Centroid> centroids = new ArrayList<>();
    private final List<Centroid> buffer = new ArrayList<>();
    private double totalWeight;
    private double min = Double.POSITIVE_INFINITY;
    private double max = Double.NEGATIVE_INFINITY;

    public TDigest(double compression) {
        this.compression = MathGuards.requireAtLeast((int) Math.floor(compression), 10, "compression");
        this.maxBuffer = Math.max(64, (int) Math.ceil(compression * 5.0));
    }

    public void add(double value) {
        add(value, 1.0);
    }

    public void add(double value, double weight) {
        MathGuards.requireFinite(value, "value");
        MathGuards.requirePositive(weight, "weight");
        buffer.add(new Centroid(value, weight));
        totalWeight += weight;
        if (value < min) {
            min = value;
        }
        if (value > max) {
            max = value;
        }
        if (buffer.size() >= maxBuffer) {
            compress();
        }
    }

    public void compress() {
        if (buffer.isEmpty()) {
            return;
        }
        List<Centroid> all = new ArrayList<>(centroids.size() + buffer.size());
        all.addAll(centroids);
        all.addAll(buffer);
        centroids.clear();
        buffer.clear();

        all.sort(Comparator.comparingDouble(c -> c.mean));
        double total = 0.0;
        for (Centroid c : all) {
            total += c.weight;
        }

        double weightSoFar = 0.0;
        Centroid current = new Centroid(all.get(0).mean, all.get(0).weight);
        for (int i = 1; i < all.size(); i++) {
            Centroid next = all.get(i);
            double proposed = current.weight + next.weight;
            double q0 = weightSoFar / total;
            double q1 = (weightSoFar + proposed) / total;
            double kLimit = Math.min(k(q0), k(q1)) + 1.0;
            if (proposed <= total * Math.max(1e-6, (kLimit - k(q0)) / compression) || k(q1) - k(q0) <= 1.0) {
                double newWeight = current.weight + next.weight;
                current.mean += (next.weight / newWeight) * (next.mean - current.mean);
                current.weight = newWeight;
            } else {
                centroids.add(current);
                weightSoFar += current.weight;
                current = new Centroid(next.mean, next.weight);
            }
        }
        centroids.add(current);
    }

    public double quantile(double q) {
        MathGuards.requireProbability(q, "q");
        compress();
        if (centroids.isEmpty()) {
            return Double.NaN;
        }
        if (centroids.size() == 1 || q == 0.0) {
            return q == 0.0 ? min : centroids.get(0).mean;
        }
        if (q == 1.0) {
            return max;
        }
        double target = q * totalWeight;
        double cum = 0.0;
        for (int i = 0; i < centroids.size(); i++) {
            Centroid c = centroids.get(i);
            double half = 0.5 * c.weight;
            if (target < cum + half) {
                if (i == 0) {
                    return min + (target / half) * (c.mean - min);
                }
                Centroid prev = centroids.get(i - 1);
                double prevMid = cum - 0.5 * prev.weight;
                double frac = (target - prevMid) / (0.5 * (prev.weight + c.weight));
                return prev.mean + frac * (c.mean - prev.mean);
            }
            cum += c.weight;
        }
        return max;
    }

    public double totalWeight() {
        return totalWeight;
    }

    public int centroidCount() {
        compress();
        return centroids.size();
    }

    public double min() {
        return min;
    }

    public double max() {
        return max;
    }

    private double k(double q) {
        double clamped = MathGuards.clamp(q, 0.0, 1.0);
        return (compression / (2.0 * Math.PI)) * Math.asin(2.0 * clamped - 1.0);
    }
}
