package com.grindbandit.curriculum;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * Tracks per-skill mastery velocity and acceleration over rolling attempt
 * windows to identify stalling topics and fast-progressing learners.
 */
public final class MasteryVelocityTracker {

    public static final class Sample {
        public final long timestampSeconds;
        public final double masteryScore;

        public Sample(long timestampSeconds, double masteryScore) {
            this.timestampSeconds = timestampSeconds;
            this.masteryScore = Math.max(0.0, Math.min(1.0, masteryScore));
        }
    }

    private final int maxWindow;
    private final Deque<Sample> history = new ArrayDeque<>();

    public MasteryVelocityTracker(int maxWindow) {
        this.maxWindow = Math.max(2, maxWindow);
    }

    public void record(long timestampSeconds, double masteryScore) {
        if (history.size() >= maxWindow) {
            history.pollFirst();
        }
        history.addLast(new Sample(timestampSeconds, masteryScore));
    }

    public int count() {
        return history.size();
    }

    public double latestMastery() {
        return history.isEmpty() ? 0.0 : history.peekLast().masteryScore;
    }

    public double velocityPerDay() {
        if (history.size() < 2) return 0.0;
        Sample[] arr = history.toArray(new Sample[0]);
        double t0 = arr[0].timestampSeconds;
        double sumT = 0.0, sumY = 0.0, sumTT = 0.0, sumTY = 0.0;
        int n = arr.length;
        for (Sample s : arr) {
            double dtDays = (s.timestampSeconds - t0) / 86400.0;
            sumT += dtDays;
            sumY += s.masteryScore;
            sumTT += dtDays * dtDays;
            sumTY += dtDays * s.masteryScore;
        }
        double denom = n * sumTT - sumT * sumT;
        if (Math.abs(denom) < 1e-12) return 0.0;
        return (n * sumTY - sumT * sumY) / denom;
    }

    public boolean isStalling(double minVelocityPerDay) {
        return history.size() >= maxWindow && velocityPerDay() < minVelocityPerDay;
    }

    public double estimatedDaysToTarget(double targetMastery) {
        double cur = latestMastery();
        if (cur >= targetMastery) return 0.0;
        double vel = velocityPerDay();
        if (vel <= 1e-6) return Double.POSITIVE_INFINITY;
        return (targetMastery - cur) / vel;
    }
}
