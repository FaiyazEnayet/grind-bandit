package com.grindbandit.streaming;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;

/**
 * HyperLogLog (Flajolet et al. 2007) probabilistic cardinality estimator for
 * counting distinct learners, sessions, or problem IDs in bounded memory.
 */
public final class HyperLogLog {

    private final int precision;
    private final int numRegisters;
    private final byte[] registers;
    private final double alpha;

    public HyperLogLog(int precision) {
        if (precision < 4 || precision > 16) {
            throw new IllegalArgumentException("precision must be in [4, 16]");
        }
        this.precision = precision;
        this.numRegisters = 1 << precision;
        this.registers = new byte[numRegisters];
        this.alpha = switch (numRegisters) {
            case 16 -> 0.673;
            case 32 -> 0.697;
            case 64 -> 0.709;
            default -> 0.7213 / (1.0 + 1.079 / numRegisters);
        };
    }

    public void add(String key) {
        MathGuards.requireNonNull(key, "key");
        String hex = StableHash.sha256Hex("hll:" + key);
        long hash = Long.parseUnsignedLong(hex.substring(0, 16), 16);
        int idx = (int) (hash >>> (64 - precision));
        long remaining = (hash << precision) | (1L << (precision - 1));
        byte rank = (byte) (Long.numberOfLeadingZeros(remaining) + 1);
        if (rank > registers[idx]) {
            registers[idx] = rank;
        }
    }

    public long estimate() {
        double sum = 0.0;
        int zeros = 0;
        for (byte r : registers) {
            sum += Math.pow(2.0, -r);
            if (r == 0) {
                zeros++;
            }
        }
        double raw = alpha * numRegisters * numRegisters / sum;
        if (raw <= 2.5 * numRegisters && zeros > 0) {
            return Math.round(numRegisters * Math.log((double) numRegisters / zeros));
        }
        return Math.round(raw);
    }

    public void merge(HyperLogLog other) {
        if (precision != other.precision) {
            throw new IllegalArgumentException("HyperLogLog precision mismatch");
        }
        for (int i = 0; i < numRegisters; i++) {
            if (other.registers[i] > this.registers[i]) {
                this.registers[i] = other.registers[i];
            }
        }
    }

    public int precision() {
        return precision;
    }

    public int registerCount() {
        return numRegisters;
    }
}
