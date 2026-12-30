package com.grindbandit.bandits.contextual;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;

/**
 * Epoch-Greedy contextual bandit (Langford and Zhang 2007) alternating
 * between uniform exploration epochs and greedy exploitation phases of
 * geometrically growing length.
 */
public final class EpochGreedyBandit {

    private final double explorationScale;
    private int epochNumber = 1;
    private int remainingExploit;
    private long totalSteps;
    private long exploreSteps;

    public EpochGreedyBandit(double explorationScale) {
        this.explorationScale = MathGuards.requirePositive(explorationScale, "explorationScale");
    }

    /**
     * Returns true if the current step should explore uniformly; otherwise exploit.
     */
    public boolean shouldExplore() {
        totalSteps++;
        if (remainingExploit > 0) {
            remainingExploit--;
            return false;
        }
        exploreSteps++;
        int exploitLen = Math.max(1, (int) Math.floor(explorationScale * Math.sqrt(epochNumber)));
        remainingExploit = exploitLen;
        epochNumber++;
        return true;
    }

    public int selectAction(int numActions, int greedyAction, DeterministicRng rng) {
        MathGuards.requirePositiveInt(numActions, "numActions");
        if (greedyAction < 0 || greedyAction >= numActions) {
            throw new IndexOutOfBoundsException("greedyAction=" + greedyAction);
        }
        if (shouldExplore()) {
            return rng.nextInt(numActions);
        }
        return greedyAction;
    }

    public double explorationRate() {
        return totalSteps == 0 ? 0.0 : (double) exploreSteps / totalSteps;
    }

    public int currentEpoch() {
        return epochNumber;
    }

    public long totalSteps() {
        return totalSteps;
    }
}
