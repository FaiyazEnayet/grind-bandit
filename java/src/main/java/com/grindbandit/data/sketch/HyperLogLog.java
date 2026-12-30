package com.grindbandit.data.sketch;

/**
 * Compact HyperLogLog probabilistic cardinality estimator using 64-bit SplitMix
 * hashing with small-range linear counting bias correction.
 */
public final class HyperLogLog {

    private final int p;
    private final int m;
    private final byte[] registers;
    private final double alphaM;

    public HyperLogLog(int precisionBits) {
        if (precisionBits < 4 || precisionBits > 16) {
            throw new IllegalArgumentException("precisionBits must be in [4, 16]");
        }
        this.p = precisionBits;
        this.m = 1 << p;
        this.registers = new byte[m];
        this.alphaM = switch (m) {
            case 16 -> 0.673;
            case 32 -> 0.697;
            case 64 -> 0.709;
            default -> 0.7213 / (1.0 + 1.079 / m);
        };
    }

    public void add(String value) {
        long hash = mix64(value.hashCode() * 0x9E3779B97F4A7C15L ^ value.length());
        int idx = (int) (hash >>> (64 - p));
        long w = hash << p;
        int rho = Math.min(64 - p + 1, Long.numberOfLeadingZeros(w) + 1);
        if (rho > registers[idx]) {
            registers[idx] = (byte) rho;
        }
    }

    public long estimate() {
        double sum = 0.0;
        int zeros = 0;
        for (byte reg : registers) {
            if (reg == 0) zeros++;
            sum += Math.pow(2.0, -reg);
        }
        double raw = alphaM * m * m / sum;
        if (raw <= 2.5 * m && zeros > 0) {
            raw = m * Math.log((double) m / zeros);
        }
        return Math.round(raw);
    }

    public void merge(HyperLogLog other) {
        if (this.m != other.m) {
            throw new IllegalArgumentException("Precision mismatch in HyperLogLog merge");
        }
        for (int i = 0; i < m; i++) {
            if (other.registers[i] > registers[i]) {
                registers[i] = other.registers[i];
            }
        }
    }

    public int registerCount() { return m; }

    private static long mix64(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }
}
