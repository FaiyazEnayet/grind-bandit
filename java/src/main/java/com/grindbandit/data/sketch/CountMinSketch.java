package com.grindbandit.data.sketch;

/**
 * Count-Min Sketch for sub-linear approximate frequency tracking of arm pulls,
 * user segments, or context tokens in streaming bandit pipelines.
 */
public final class CountMinSketch {

    private final int depth;
    private final int width;
    private final long[][] table;
    private final long[] seeds;
    private long totalCount;

    public CountMinSketch(int depth, int width) {
        if (depth < 1 || width < 1) {
            throw new IllegalArgumentException("depth and width must be positive");
        }
        this.depth = depth;
        this.width = width;
        this.table = new long[depth][width];
        this.seeds = new long[depth];
        for (int d = 0; d < depth; d++) {
            seeds[d] = 0x9E3779B97F4A7C15L * (d + 1L);
        }
    }

    public void add(String key, long count) {
        if (count < 0) throw new IllegalArgumentException("Count must be non-negative");
        for (int d = 0; d < depth; d++) {
            int col = hashIndex(key, seeds[d]);
            table[d][col] += count;
        }
        totalCount += count;
    }

    public long estimate(String key) {
        long min = Long.MAX_VALUE;
        for (int d = 0; d < depth; d++) {
            int col = hashIndex(key, seeds[d]);
            if (table[d][col] < min) min = table[d][col];
        }
        return min == Long.MAX_VALUE ? 0L : min;
    }

    public long totalCount() { return totalCount; }
    public int depth() { return depth; }
    public int width() { return width; }

    private int hashIndex(String key, long seed) {
        long h = seed ^ (key.hashCode() * 0xBF58476D1CE4E5B9L) ^ (key.length() * 0x94D049BB133111EBL);
        h ^= (h >>> 33);
        h *= 0xff51afd7ed558ccdL;
        h ^= (h >>> 33);
        return (int) (Math.floorMod(h, width));
    }
}
