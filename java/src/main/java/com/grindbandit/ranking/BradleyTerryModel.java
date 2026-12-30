package com.grindbandit.ranking;

import java.util.Arrays;

/**
 * Bradley-Terry maximum likelihood pairwise comparison model using the
 * Minorization-Maximization (MM) algorithm.
 */
public final class BradleyTerryModel {

    private final double[] skills;

    public BradleyTerryModel(int numItems) {
        this.skills = new double[numItems];
        Arrays.fill(this.skills, 1.0);
    }

    public void fit(double[][] winsMatrix, int maxIter, double tol) {
        int n = skills.length;
        double[] next = new double[n];

        for (int iter = 0; iter < maxIter; iter++) {
            for (int i = 0; i < n; i++) {
                double wSum = 0.0;
                double denom = 0.0;
                for (int j = 0; j < n; j++) {
                    if (i == j) continue;
                    double nGames = winsMatrix[i][j] + winsMatrix[j][i];
                    if (nGames > 0.0) {
                        wSum += winsMatrix[i][j];
                        denom += nGames / Math.max(1e-12, skills[i] + skills[j]);
                    }
                }
                next[i] = denom > 1e-12 ? Math.max(1e-6, wSum / denom) : skills[i];
            }
            double geomMean = 0.0;
            for (int i = 0; i < n; i++) {
                geomMean += Math.log(next[i]);
            }
            geomMean = Math.exp(geomMean / n);
            double maxDiff = 0.0;
            for (int i = 0; i < n; i++) {
                next[i] /= geomMean;
                double diff = Math.abs(next[i] - skills[i]);
                if (diff > maxDiff) maxDiff = diff;
                skills[i] = next[i];
            }
            if (maxDiff <= tol) break;
        }
    }

    public double winProbability(int i, int j) {
        return skills[i] / (skills[i] + skills[j]);
    }

    public double[] getSkills() {
        return skills.clone();
    }
}
