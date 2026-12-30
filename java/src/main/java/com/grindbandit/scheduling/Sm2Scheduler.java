package com.grindbandit.scheduling;

/**
 * SuperMemo-2 (SM-2) spaced repetition scheduler computing next review interval,
 * updated ease factor, and repetition streak from a learner quality score [0..5].
 */
public final class Sm2Scheduler {

    public static final class CardState {
        public final int repetitions;
        public final int intervalDays;
        public final double easeFactor;
        public final int lapses;

        public CardState(int repetitions, int intervalDays, double easeFactor, int lapses) {
            this.repetitions = repetitions;
            this.intervalDays = intervalDays;
            this.easeFactor = easeFactor;
            this.lapses = lapses;
        }

        public static CardState initial() {
            return new CardState(0, 0, 2.5, 0);
        }
    }

    public static final double MIN_EASE_FACTOR = 1.3;

    private Sm2Scheduler() {}

    public static CardState review(CardState state, int quality) {
        if (quality < 0 || quality > 5) {
            throw new IllegalArgumentException("quality must be in [0, 5]");
        }
        int reps = state.repetitions;
        int interval = state.intervalDays;
        int lapses = state.lapses;
        double ef = state.easeFactor;

        if (quality < 3) {
            reps = 0;
            interval = 1;
            lapses += 1;
        } else {
            if (reps == 0) {
                interval = 1;
            } else if (reps == 1) {
                interval = 6;
            } else {
                interval = (int) Math.max(1, Math.round(interval * ef));
            }
            reps += 1;
        }

        double qDiff = 5.0 - quality;
        ef = ef + (0.1 - qDiff * (0.08 + qDiff * 0.02));
        if (ef < MIN_EASE_FACTOR) {
            ef = MIN_EASE_FACTOR;
        }
        return new CardState(reps, interval, ef, lapses);
    }

    public static double estimatedRecallProbability(CardState state, double elapsedDays) {
        if (state.intervalDays <= 0) {
            return elapsedDays <= 0.0 ? 1.0 : 0.5;
        }
        double stability = Math.max(0.5, state.intervalDays / Math.log(1.0 / 0.9));
        return Math.exp(-Math.max(0.0, elapsedDays) / stability);
    }
}
