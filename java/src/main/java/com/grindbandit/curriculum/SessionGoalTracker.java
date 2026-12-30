package com.grindbandit.curriculum;

/**
 * Tracks learner session progress against time, item count, and mastery-gain
 * completion targets.
 */
public final class SessionGoalTracker {

    private final int targetItems;
    private final double targetMinutes;
    private final double targetMasteryGain;

    private int completedItems;
    private double elapsedMinutes;
    private double masteryGain;

    public SessionGoalTracker(int targetItems, double targetMinutes, double targetMasteryGain) {
        this.targetItems = Math.max(1, targetItems);
        this.targetMinutes = Math.max(1.0, targetMinutes);
        this.targetMasteryGain = Math.max(0.0, targetMasteryGain);
    }

    public void recordItem(double durationMinutes, double deltaMastery) {
        completedItems++;
        elapsedMinutes += Math.max(0.0, durationMinutes);
        masteryGain += Math.max(0.0, deltaMastery);
    }

    public double completionFraction() {
        double fItems = (double) completedItems / targetItems;
        double fTime = elapsedMinutes / targetMinutes;
        double fGain = targetMasteryGain > 0.0 ? masteryGain / targetMasteryGain : 1.0;
        return Math.min(1.0, Math.max(fItems, Math.max(fTime, fGain)));
    }

    public boolean isGoalMet() {
        return completedItems >= targetItems
                || elapsedMinutes >= targetMinutes
                || (targetMasteryGain > 0.0 && masteryGain >= targetMasteryGain);
    }

    public int completedItems() { return completedItems; }
    public double elapsedMinutes() { return elapsedMinutes; }
    public double masteryGain() { return masteryGain; }
}
