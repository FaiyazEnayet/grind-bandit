package com.grindbandit.streaming;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;
import java.util.BitSet;

/**
 * Deterministic Bloom filter supporting configurable capacity and target
 * false-positive probability for deduplicating attempt or recommendation IDs.
 */
public final class BloomFilter {

    private final int bitSize;
    private final int numHashes;
    private final BitSet bits;
    private long inserted;

    public BloomFilter(int bitSize, int numHashes) {
        this.bitSize = MathGuards.requirePositiveInt(bitSize, "bitSize");
        this.numHashes = MathGuards.requirePositiveInt(numHashes, "numHashes");
        this.bits = new BitSet(bitSize);
    }

    public static BloomFilter create(int expectedElements, double falsePositiveRate) {
        MathGuards.requirePositiveInt(expectedElements, "expectedElements");
        MathGuards.requireOpenInterval(falsePositiveRate, 0.0, 1.0, "falsePositiveRate");
        double ln2 = Math.log(2.0);
        int m = Math.max(64, (int) Math.ceil(-(expectedElements * Math.log(falsePositiveRate)) / (ln2 * ln2)));
        int k = Math.max(1, (int) Math.round(((double) m / expectedElements) * ln2));
        return new BloomFilter(m, k);
    }

    public void add(String key) {
        MathGuards.requireNonNull(key, "key");
        long[] pair = hashPair(key);
        for (int i = 0; i < numHashes; i++) {
            int idx = indexFor(pair[0], pair[1], i);
            bits.set(idx);
        }
        inserted++;
    }

    public boolean mightContain(String key) {
        MathGuards.requireNonNull(key, "key");
        long[] pair = hashPair(key);
        for (int i = 0; i < numHashes; i++) {
            int idx = indexFor(pair[0], pair[1], i);
            if (!bits.get(idx)) {
                return false;
            }
        }
        return true;
    }

    public double fillRatio() {
        return (double) bits.cardinality() / bitSize;
    }

    public double estimatedFalsePositiveRate() {
        return Math.pow(fillRatio(), numHashes);
    }

    public int bitSize() {
        return bitSize;
    }

    public int numHashes() {
        return numHashes;
    }

    public long insertedCount() {
        return inserted;
    }

    private static long[] hashPair(String key) {
        String hex = StableHash.sha256Hex("bloom:" + key);
        long h1 = Long.parseUnsignedLong(hex.substring(0, 15), 16);
        long h2 = Long.parseUnsignedLong(hex.substring(16, 31), 16);
        return new long[]{h1, h2 | 1L};
    }

    private int indexFor(long h1, long h2, int i) {
        long combined = (h1 + i * h2) & Long.MAX_VALUE;
        return (int) (combined % bitSize);
    }
}
