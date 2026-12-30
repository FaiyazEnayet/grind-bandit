package com.grindbandit.curriculum;

/**
 * Adaptive difficulty tier controller advancing or stepping back drill
 * difficulty based on rolling accuracy relative to target challenge zone.
 */
public final class DifficultyLadderController {

    private final int minTier;
    private final int maxTier;
    private final double promoteThreshold;
    private final double demoteThreshold;
    private final int windowSize;

    private int currentTier;
    private int attemptsInWindow;
    private int correctInWindow;

    public DifficultyLadderController(
            int minTier,
            int maxTier,
            int initialTier,
            double promoteThreshold,
            double demoteThreshold,
            int windowSize) {
        this.minTier = minTier;
        this.maxTier = maxTier;
        this.currentTier = Math.max(minTier, Math.min(maxTier, initialTier));
        this.promoteThreshold = promoteThreshold;
        this.demoteThreshold = demoteThreshold;
        this.windowSize = Math.max(1, windowSize);
    }

    public int recordOutcome(boolean correct) {
        attemptsInWindow++;
        if (correct) correctInWindow++;
        if (attemptsInWindow >= windowSize) {
            double acc = (double) correctInWindow / attemptsInWindow;
            if (acc >= promoteThreshold && currentTier < maxTier) {
                currentTier++;
            } else if (acc <= demoteThreshold && currentTier > minTier) {
                currentTier--;
            }
            attemptsInWindow = 0;
            correctInWindow = 0;
        }
        return currentTier;
    }

    public int currentTier() {
        return currentTier;
    }

    public double windowAccuracy() {
        return attemptsInWindow > 0 ? (double) correctInWindow / attemptsInWindow : 0.0;
    }
}
