package com.grindbandit.metrics.ranking;

/**
 * Expected Reciprocal Rank (ERR) cascade metric modeling sequential user
 * satisfaction down a ranked slate of items.
 */
public final class ExpectedReciprocalRank {

    private ExpectedReciprocalRank() {}

    public static double err(double[] gradedRelevances, double maxGrade) {
        if (gradedRelevances == null || gradedRelevances.length == 0) return 0.0;
        double denom = Math.pow(2.0, Math.max(1.0, maxGrade));
        double pContinue = 1.0;
        double score = 0.0;
        for (int i = 0; i < gradedRelevances.length; i++) {
            double rel = Math.max(0.0, Math.min(maxGrade, gradedRelevances[i]));
            double rProb = (Math.pow(2.0, rel) - 1.0) / denom;
            score += pContinue * (rProb / (i + 1.0));
            pContinue *= (1.0 - rProb);
        }
        return score;
    }
}
