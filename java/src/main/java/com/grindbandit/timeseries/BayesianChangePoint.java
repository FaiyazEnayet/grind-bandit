package com.grindbandit.timeseries;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Simplified Bayesian Online Change-Point Detection (BOCPD, Adams and MacKay 2007)
 * with constant hazard rate and conjugate Gaussian predictive likelihood.
 */
public final class BayesianChangePoint {

    private final double hazard;
    private final double priorMean;
    private final double priorVar;
    private final double obsVar;
    private double[] runLengthProbs = new double[]{1.0};
    private double[] sumX = new double[]{0.0};
    private double[] countX = new double[]{0.0};

    public BayesianChangePoint(double hazard, double priorMean, double priorVar, double obsVar) {
        this.hazard = MathGuards.requireOpenInterval(hazard, 0.0, 1.0, "hazard");
        this.priorMean = MathGuards.requireFinite(priorMean, "priorMean");
        this.priorVar = MathGuards.requirePositive(priorVar, "priorVar");
        this.obsVar = MathGuards.requirePositive(obsVar, "obsVar");
    }

    /**
     * Updates run-length posterior and returns the posterior probability of a
     * changepoint (run length == 0) at the current observation.
     */
    public double update(double x) {
        MathGuards.requireFinite(x, "x");
        int m = runLengthProbs.length;
        double[] nextR = new double[m + 1];
        double[] nextSum = new double[m + 1];
        double[] nextCount = new double[m + 1];

        double cpMass = 0.0;
        for (int r = 0; r < m; r++) {
            double postPrec = (1.0 / priorVar) + (countX[r] / obsVar);
            double postVar = 1.0 / postPrec;
            double postMean = postVar * ((priorMean / priorVar) + (sumX[r] / obsVar));
            double predStd = Math.sqrt(postVar + obsVar);
            double like = Math.max(1e-30, SpecialFunctions.normPdf((x - postMean) / predStd) / predStd);
            double growth = runLengthProbs[r] * like * (1.0 - hazard);
            cpMass += runLengthProbs[r] * like * hazard;
            nextR[r + 1] = growth;
            nextSum[r + 1] = sumX[r] + x;
            nextCount[r + 1] = countX[r] + 1.0;
        }
        nextR[0] = cpMass;
        nextSum[0] = 0.0;
        nextCount[0] = 0.0;

        double norm = 0.0;
        for (double v : nextR) {
            norm += v;
        }
        if (norm > 0.0) {
            for (int i = 0; i < nextR.length; i++) {
                nextR[i] /= norm;
            }
        }
        this.runLengthProbs = nextR;
        this.sumX = nextSum;
        this.countX = nextCount;
        return runLengthProbs[0];
    }

    public int mapRunLength() {
        int best = 0;
        for (int i = 1; i < runLengthProbs.length; i++) {
            if (runLengthProbs[i] > runLengthProbs[best]) {
                best = i;
            }
        }
        return best;
    }
}
