package com.grindbandit.sim.synthetic;

import java.util.Random;

/**
 * Generates synthetic logged events with observation delays and right-censoring
 * flags for testing delayed-feedback OPE correction routines.
 */
public final class DelayedLogGenerator {

    public static final class LogRow {
        public final int step;
        public final int action;
        public final boolean converted;
        public final int delay;
        public final boolean censored;

        public LogRow(int step, int action, boolean converted, int delay, boolean censored) {
            this.step = step;
            this.action = action;
            this.converted = converted;
            this.delay = delay;
            this.censored = censored;
        }
    }

    private DelayedLogGenerator() {}

    public static LogRow[] generate(int horizon, double[] convRates, double meanDelay, long seed) {
        Random rng = new Random(seed);
        LogRow[] rows = new LogRow[horizon];
        double p = 1.0 / Math.max(1.0, meanDelay);
        for (int t = 0; t < horizon; t++) {
            int action = rng.nextInt(convRates.length);
            boolean conv = rng.nextDouble() < convRates[action];
            double u = Math.max(1e-12, rng.nextDouble());
            int delay = (int) Math.floor(Math.log(u) / Math.log(Math.max(1e-6, 1.0 - p)));
            boolean censored = conv && (t + delay >= horizon);
            rows[t] = new LogRow(t, action, conv && !censored, delay, censored);
        }
        return rows;
    }
}
