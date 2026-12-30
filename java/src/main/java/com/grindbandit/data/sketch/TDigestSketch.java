package com.grindbandit.data.sketch;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Lightweight centroid-merging quantile sketch inspired by t-digest for
 * streaming estimation of extreme importance weights and latency tails.
 */
public final class TDigestSketch {

    private static final class Centroid {
        double mean;
        double weight;

        Centroid(double mean, double weight) {
            this.mean = mean;
            this.weight = weight;
        }
    }

    private final List<Centroid> centroids = new ArrayList<>();
    private final int maxCentroids;
    private double totalWeight;

    public TDigestSketch(int maxCentroids) {
        this.maxCentroids = Math.max(8, maxCentroids);
    }

    public void add(double value) {
        add(value, 1.0);
    }

    public void add(double value, double weight) {
        if (!Double.isFinite(value) || weight <= 0.0) return;
        centroids.add(new Centroid(value, weight));
        totalWeight += weight;
        if (centroids.size() > maxCentroids * 2) {
            compress();
        }
    }

    public void compress() {
        if (centroids.size() <= maxCentroids) return;
        centroids.sort(Comparator.comparingDouble(c -> c.mean));
        List<Centroid> merged = new ArrayList<>(maxCentroids);
        double targetWeight = totalWeight / maxCentroids;
        Centroid current = centroids.get(0);
        for (int i = 1; i < centroids.size(); i++) {
            Centroid next = centroids.get(i);
            if (current.weight + next.weight <= targetWeight && merged.size() < maxCentroids - 1) {
                double newW = current.weight + next.weight;
                current.mean = (current.mean * current.weight + next.mean * next.weight) / newW;
                current.weight = newW;
            } else {
                merged.add(current);
                current = next;
            }
        }
        merged.add(current);
        centroids.clear();
        centroids.addAll(merged);
    }

    public double quantile(double q) {
        if (centroids.isEmpty()) return Double.NaN;
        compress();
        centroids.sort(Comparator.comparingDouble(c -> c.mean));
        double target = Math.max(0.0, Math.min(1.0, q)) * totalWeight;
        double cum = 0.0;
        for (Centroid c : centroids) {
            cum += c.weight;
            if (cum >= target) return c.mean;
        }
        return centroids.get(centroids.size() - 1).mean;
    }

    public double totalWeight() { return totalWeight; }
    public int centroidCount() { return centroids.size(); }
}
