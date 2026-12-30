package com.grindbandit.data.sketch;

import java.util.BitSet;

/**
 * Space-efficient Bloom filter using double hashing over a compact BitSet
 * for deduplicating logged impression IDs in offline evaluation streams.
 */
public final class BloomFilter {

    private final BitSet bits;
    private final int bitSize;
    private final int hashCount;
    private int inserted;

    public BloomFilter(int expectedElements, double falsePositiveRate) {
        int n = Math.max(1, expectedElements);
        double p = Math.max(1e-6, Math.min(0.5, falsePositiveRate));
        this.bitSize = Math.max(16, (int) Math.ceil(-(n * Math.log(p)) / (Math.log(2.0) * Math.log(2.0))));
        this.hashCount = Math.max(1, (int) Math.round(((double) bitSize / n) * Math.log(2.0)));
        this.bits = new BitSet(bitSize);
    }

    public void add(String item) {
        long h1 = mix(item, 0x9E3779B97F4A7C15L);
        long h2 = mix(item, 0xBF58476D1CE4E5B9L) | 1L;
        for (int i = 0; i < hashCount; i++) {
            int idx = (int) Math.floorMod(h1 + i * h2, bitSize);
            bits.set(idx);
        }
        inserted++;
    }

    public boolean mightContain(String item) {
        long h1 = mix(item, 0x9E3779B97F4A7C15L);
        long h2 = mix(item, 0xBF58476D1CE4E5B9L) | 1L;
        for (int i = 0; i < hashCount; i++) {
            int idx = (int) Math.floorMod(h1 + i * h2, bitSize);
            if (!bits.get(idx)) return false;
        }
        return true;
    }

    public double estimatedFalsePositiveRate() {
        double exp = Math.exp(-((double) hashCount * inserted) / bitSize);
        return Math.pow(1.0 - exp, hashCount);
    }

    public int bitSize() { return bitSize; }
    public int hashCount() { return hashCount; }

    private static long mix(String s, long seed) {
        long h = seed;
        for (int i = 0; i < s.length(); i++) {
            h = (h * 31L) + s.charAt(i);
            h ^= (h >>> 29);
        }
        return h;
    }
}
