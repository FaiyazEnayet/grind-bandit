package com.grindbandit.evaluation.ext;

/**
 * Evaluates first-order stochastic dominance and pairwise win-rate matrices
 * across competing bandit policies over matched simulation seeds.
 */
public final class PolicyDominanceTest {

    public static final class PairwiseResult {
        public final double winRateA;
        public final double winRateB;
        public final double tieRate;
        public final double meanAdvantage;

        public PairwiseResult(double winRateA, double winRateB, double tieRate, double meanAdvantage) {
            this.winRateA = winRateA;
            this.winRateB = winRateB;
            this.tieRate = tieRate;
            this.meanAdvantage = meanAdvantage;
        }
    }

    private PolicyDominanceTest() {}

    public static PairwiseResult compare(double[] scoresA, double[] scoresB, double tieTol) {
        int n = Math.min(scoresA.length, scoresB.length);
        if (n == 0) return new PairwiseResult(0.0, 0.0, 0.0, 0.0);
        int winsA = 0;
        int winsB = 0;
        int ties = 0;
        double diffSum = 0.0;
        for (int i = 0; i < n; i++) {
            double d = scoresA[i] - scoresB[i];
            diffSum += d;
            if (Math.abs(d) <= tieTol) ties++;
            else if (d > 0.0) winsA++;
            else winsB++;
        }
        return new PairwiseResult((double) winsA / n, (double) winsB / n, (double) ties / n, diffSum / n);
    }

    public static double[][] winMatrix(double[][] policyScores, double tieTol) {
        int k = policyScores.length;
        double[][] mat = new double[k][k];
        for (int i = 0; i < k; i++) {
            for (int j = 0; j < k; j++) {
                if (i == j) {
                    mat[i][j] = 0.5;
                } else {
                    mat[i][j] = compare(policyScores[i], policyScores[j], tieTol).winRateA;
                }
            }
        }
        return mat;
    }
}
