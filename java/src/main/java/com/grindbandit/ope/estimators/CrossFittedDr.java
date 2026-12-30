package com.grindbandit.ope.estimators;

/**
 * K-fold cross-fitted Doubly Robust (DR) estimator using deterministic round-robin
 * folds so nuisance reward models never overfit the samples on which residuals are scored.
 */
public final class CrossFittedDr {

    public static final class Result {
        public final double estimate;
        public final double standardError;
        public final double[] foldEstimates;
        public final double dmEstimate;

        public Result(double estimate, double standardError, double[] foldEstimates, double dmEstimate) {
            this.estimate = estimate;
            this.standardError = standardError;
            this.foldEstimates = foldEstimates;
            this.dmEstimate = dmEstimate;
        }
    }

    private CrossFittedDr() {}

    public static Result estimate(double[][] contexts, int[] actions, double[] rewards,
                                  double[] loggedProbs, double[][] targetProbs,
                                  int folds, double ridge) {
        int n = rewards.length;
        int kFolds = Math.max(2, Math.min(folds, n));
        int numActions = targetProbs[0].length;
        int dim = contexts[0].length;

        double[] terms = new double[n];
        double[] dmTerms = new double[n];
        double[] foldSum = new double[kFolds];
        int[] foldCnt = new int[kFolds];

        for (int f = 0; f < kFolds; f++) {
            int trainCount = 0;
            for (int i = 0; i < n; i++) {
                if (i % kFolds != f) trainCount++;
            }
            double[][] trainX = new double[trainCount][dim];
            int[] trainA = new int[trainCount];
            double[] trainY = new double[trainCount];
            int idx = 0;
            for (int i = 0; i < n; i++) {
                if (i % kFolds != f) {
                    trainX[idx] = contexts[i];
                    trainA[idx] = actions[i];
                    trainY[idx] = rewards[i];
                    idx++;
                }
            }
            DirectMethodLinear dm = new DirectMethodLinear(numActions, dim, ridge);
            dm.fit(trainX, trainA, trainY);

            for (int i = 0; i < n; i++) {
                if (i % kFolds != f) continue;
                double expected = 0.0;
                for (int a = 0; a < numActions; a++) {
                    expected += targetProbs[i][a] * dm.predict(contexts[i], a);
                }
                int aObs = actions[i];
                double w = targetProbs[i][aObs] / Math.max(1e-12, loggedProbs[i]);
                double term = expected + w * (rewards[i] - dm.predict(contexts[i], aObs));
                terms[i] = term;
                dmTerms[i] = expected;
                foldSum[f] += term;
                foldCnt[f]++;
            }
        }

        double mean = 0.0;
        double dmMean = 0.0;
        for (int i = 0; i < n; i++) {
            mean += terms[i];
            dmMean += dmTerms[i];
        }
        mean /= n;
        dmMean /= n;
        double ss = 0.0;
        for (double t : terms) {
            double d = t - mean;
            ss += d * d;
        }
        double se = n > 1 ? Math.sqrt(ss / (n * (n - 1.0))) : 0.0;
        double[] foldEst = new double[kFolds];
        for (int f = 0; f < kFolds; f++) {
            foldEst[f] = foldCnt[f] == 0 ? 0.0 : foldSum[f] / foldCnt[f];
        }
        return new Result(mean, se, foldEst, dmMean);
    }
}
