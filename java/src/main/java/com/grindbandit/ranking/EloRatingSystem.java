package com.grindbandit.ranking;

/**
 * Elo pairwise skill rating system for ranking bandit policies, learners,
 * or drill items from head-to-head outcome comparisons.
 */
public final class EloRatingSystem {

    private final double kFactor;
    private final double initialRating;

    public EloRatingSystem(double kFactor, double initialRating) {
        this.kFactor = kFactor;
        this.initialRating = initialRating;
    }

    public static EloRatingSystem standard() {
        return new EloRatingSystem(32.0, 1500.0);
    }

    public double expectedScore(double ratingA, double ratingB) {
        return 1.0 / (1.0 + Math.pow(10.0, (ratingB - ratingA) / 400.0));
    }

    public double[] updatePair(double ratingA, double ratingB, double scoreA) {
        double expA = expectedScore(ratingA, ratingB);
        double expB = 1.0 - expA;
        double scoreB = 1.0 - scoreA;
        return new double[]{
                ratingA + kFactor * (scoreA - expA),
                ratingB + kFactor * (scoreB - expB)
        };
    }

    public double initialRating() {
        return initialRating;
    }
}
