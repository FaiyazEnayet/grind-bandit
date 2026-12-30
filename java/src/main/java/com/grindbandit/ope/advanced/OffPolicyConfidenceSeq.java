package com.grindbandit.ope.advanced;

/**
 * Empirical Bernstein anytime-valid confidence sequence for sequential
 * offline policy evaluation with bounded rewards in [0, range].
 */
public final class OffPolicyConfidenceSeq {

    public static final class Interval {
        public final double mean;
        public final double radius;
        public final double lower;
        public final double upper;

        public Interval(double mean, double radius) {
            this.mean = mean;
            this.radius = radius;
            this.lower = mean - radius;
            this.upper = mean + radius;
        }
    }

    private final double range;
    private final double alpha;
    private long count;
    private double mean;
    private double m2;

    public OffPolicyConfidenceSeq(double range, double alpha) {
        this.range = Math.max(1e-6, range);
        this.alpha = Math.max(1e-6, Math.min(0.5, alpha));
    }

    public void update(double weightedReward) {
        count++;
        double delta = weightedReward - mean;
        mean += delta / count;
        double delta2 = weightedReward - mean;
        m2 += delta * delta2;
    }

    public Interval currentInterval() {
        if (count == 0) {
            return new Interval(0.0, range);
        }
        double var = count > 1 ? m2 / (count - 1) : range * range;
        double logTerm = Math.log(2.0 * (count + 1.0) * (count + 1.0) / alpha);
        double radius = Math.sqrt((2.0 * Math.max(0.0, var) * logTerm) / count)
                + (3.0 * range * logTerm) / count;
        return new Interval(mean, radius);
    }

    public long count() {
        return count;
    }
}
