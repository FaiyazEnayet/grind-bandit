package com.grindbandit.scheduling;

import java.util.Arrays;

/**
 * Leitner box spaced-repetition scheduler with configurable box interval ladder
 * and demotion rules for spaced practice drills.
 */
public final class LeitnerBoxScheduler {

    private final int[] intervalDaysByBox;
    private final boolean demoteToFirstBoxOnMiss;

    public LeitnerBoxScheduler(int[] intervalDaysByBox, boolean demoteToFirstBoxOnMiss) {
        if (intervalDaysByBox == null || intervalDaysByBox.length == 0) {
            throw new IllegalArgumentException("intervalDaysByBox must be non-empty");
        }
        this.intervalDaysByBox = intervalDaysByBox.clone();
        this.demoteToFirstBoxOnMiss = demoteToFirstBoxOnMiss;
    }

    public static LeitnerBoxScheduler standardFiveBox() {
        return new LeitnerBoxScheduler(new int[]{1, 2, 4, 8, 16}, true);
    }

    public int numBoxes() {
        return intervalDaysByBox.length;
    }

    public int nextBox(int currentBox, boolean correct) {
        int clamped = Math.max(0, Math.min(intervalDaysByBox.length - 1, currentBox));
        if (correct) {
            return Math.min(intervalDaysByBox.length - 1, clamped + 1);
        }
        return demoteToFirstBoxOnMiss ? 0 : Math.max(0, clamped - 1);
    }

    public int nextIntervalDays(int boxIndex) {
        int clamped = Math.max(0, Math.min(intervalDaysByBox.length - 1, boxIndex));
        return intervalDaysByBox[clamped];
    }

    public int[] intervalLadder() {
        return Arrays.copyOf(intervalDaysByBox, intervalDaysByBox.length);
    }

    public double masteryRatio(int[] itemBoxes) {
        if (itemBoxes == null || itemBoxes.length == 0) {
            return 0.0;
        }
        int maxBox = Math.max(1, intervalDaysByBox.length - 1);
        double sum = 0.0;
        for (int b : itemBoxes) {
            sum += Math.max(0, Math.min(maxBox, b)) / (double) maxBox;
        }
        return sum / itemBoxes.length;
    }
}
