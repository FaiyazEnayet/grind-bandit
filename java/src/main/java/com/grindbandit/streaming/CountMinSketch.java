package com.grindbandit.streaming;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;

/**
 * Count-Min Sketch (Cormode and Muthukrishnan 2005) for sub-linear frequency
 * estimation of arms, learners, or context tokens in streaming bandit logs.
 */
public final class CountMinSketch {

    private final int depth;
    private final int width;
    private final long[][] table;
    private long totalCount;

    public CountMinSketch(int depth, int width) {
        this.depth = MathGuards.requirePositiveInt(depth, "depth");
        this.width = MathGuards.requirePositiveInt(width, "width");
        this.table = new long[depth][width];
    }

    public static CountMinSketch forErrorBounds(double epsilon, double delta) {
        MathGuards.requireOpenInterval(epsilon, 0.0, 1.0, "epsilon");
        MathGuards.requireOpenInterval(delta, 0.0, 1.0, "delta");
        int w = Math.max(16, (int) Math.ceil(Math.E / epsilon));
        int d = Math.max(2, (int) Math.ceil(Math.log(1.0 / delta)));
        return new CountMinSketch(d, w);
    }

    public void add(String key) {
        add(key, 1L);
    }

    public void add(String key, long count) {
        MathGuards.requireNonNull(key, "key");
        if (count < 0) {
            throw new IllegalArgumentException("count must be non-negative");
        }
        for (int r = 0; r < depth; r++) {
            int col = hashColumn(key, r);
            table[r][col] += count;
        }
        totalCount += count;
    }

    public long estimate(String key) {
        MathGuards.requireNonNull(key, "key");
        long min = Long.MAX_VALUE;
        for (int r = 0; r < depth; r++) {
            int col = hashColumn(key, r);
            min = Math.min(min, table[r][col]);
        }
        return min == Long.MAX_VALUE ? 0L : min;
    }

    public double estimateFraction(String key) {
        return totalCount == 0 ? 0.0 : (double) estimate(key) / totalCount;
    }

    public void merge(CountMinSketch other) {
        if (depth != other.depth || width != other.width) {
            throw new IllegalArgumentException("Sketch dimensions must match to merge");
        }
        for (int r = 0; r < depth; r++) {
            for (int c = 0; c < width; c++) {
                this.table[r][c] += other.table[r][c];
            }
        }
        this.totalCount += other.totalCount;
    }

    public int depth() {
        return depth;
    }

    public int width() {
        return width;
    }

    public long totalCount() {
        return totalCount;
    }

    private int hashColumn(String key, int row) {
        String h = StableHash.sha256Hex("cms:" + row + ":" + key);
        long v = Long.parseUnsignedLong(h.substring(0, 12), 16);
        return (int) (v % width);
    }
}
