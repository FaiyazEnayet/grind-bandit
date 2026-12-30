package com.grindbandit.causal;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.models.RidgeRegressionModel;

/**
 * Cross-fitted Partially Linear Double/Debiased Machine Learning (Chernozhukov
 * et al. 2018) estimator for causal treatment effect theta in Y = theta*D + g(X) + eps.
 */
public final class DoubleMachineLearning {

    public record DmlResult(
            double theta,
            double standardError,
            double ciLower,
            double ciUpper,
            double outcomeRmse,
            double treatmentRmse,
            int folds) {
    }

    private DoubleMachineLearning() {
    }

    public static DmlResult estimatePlr(
            double[][] x,
            double[] treatment,
            double[] outcome,
            int numFolds,
            double ridgeLambda) {
        MathGuards.requireNonNull(x, "x");
        MathGuards.requireSameLength(treatment, outcome, "treatment", "outcome");
        MathGuards.requireAtLeast(numFolds, 2, "numFolds");
        MathGuards.requireNonNegative(ridgeLambda, "ridgeLambda");
        int n = x.length;
        if (n != outcome.length || n < numFolds * 2) {
            throw new IllegalArgumentException("Insufficient rows for cross-fitting");
        }

        double[] yRes = new double[n];
        double[] dRes = new double[n];
        double ySqErr = 0.0;
        double dSqErr = 0.0;

        for (int f = 0; f < numFolds; f++) {
            int testCount = 0;
            for (int i = 0; i < n; i++) {
                if (i % numFolds == f) {
                    testCount++;
                }
            }
            int trainCount = n - testCount;
            double[][] xTr = new double[trainCount][];
            double[] yTr = new double[trainCount];
            double[] dTr = new double[trainCount];
            int p = 0;
            for (int i = 0; i < n; i++) {
                if (i % numFolds != f) {
                    xTr[p] = x[i];
                    yTr[p] = outcome[i];
                    dTr[p] = treatment[i];
                    p++;
                }
            }
            RidgeRegressionModel mY = new RidgeRegressionModel(ridgeLambda, true).fit(xTr, yTr);
            RidgeRegressionModel mD = new RidgeRegressionModel(ridgeLambda, true).fit(xTr, dTr);

            for (int i = 0; i < n; i++) {
                if (i % numFolds == f) {
                    double ry = outcome[i] - mY.predictRow(x[i]);
                    double rd = treatment[i] - mD.predictRow(x[i]);
                    yRes[i] = ry;
                    dRes[i] = rd;
                    ySqErr += ry * ry;
                    dSqErr += rd * rd;
                }
            }
        }

        double num = 0.0;
        double den = 0.0;
        for (int i = 0; i < n; i++) {
            num += dRes[i] * yRes[i];
            den += dRes[i] * dRes[i];
        }
        double theta = den <= 1e-12 ? 0.0 : num / den;

        // Neyman-orthogonal influence function variance estimator
        double j = den / n;
        double scoreVar = 0.0;
        for (int i = 0; i < n; i++) {
            double psi = dRes[i] * (yRes[i] - theta * dRes[i]);
            scoreVar += psi * psi;
        }
        scoreVar /= n;
        double se = j <= 1e-12 ? 0.0 : Math.sqrt(scoreVar / (j * j * n));
        double[] ci = DescriptiveStats.normalCi95(theta, se);
        return new DmlResult(
                theta,
                se,
                ci[0],
                ci[1],
                Math.sqrt(ySqErr / n),
                Math.sqrt(dSqErr / n),
                numFolds);
    }
}
