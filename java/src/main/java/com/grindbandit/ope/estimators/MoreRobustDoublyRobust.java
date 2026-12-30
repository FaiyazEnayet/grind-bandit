package com.grindbandit.ope.estimators;

/**
 * More Robust Doubly Robust (MRDR) and shrinkage-DR estimator that scales the
 * importance-weighted residual correction to minimize mean squared error.
 */
public final class MoreRobustDoublyRobust {

    public static final class Result {
        public final double estimate;
        public final double standardError;
        public final double shrinkageFactor;
        public final double dmComponent;
        public final double residualComponent;

        public Result(double estimate, double standardError, double shrinkageFactor,
                      double dmComponent, double residualComponent) {
            this.estimate = estimate;
            this.standardError = standardError;
            this.shrinkageFactor = shrinkageFactor;
            this.dmComponent = dmComponent;
            this.residualComponent = residualComponent;
        }
    }

    private MoreRobustDoublyRobust() {}

    public static Result estimate(int[] actions, double[] rewards, double[] loggedProbs,
                                  double[][] targetProbs, double[][] predictedRewards,
                                  double lambda) {
        int n = rewards.length;
        if (n == 0 || actions.length != n || loggedProbs.length != n) {
            throw new IllegalArgumentException("Input arrays must be non-empty and aligned");
        }
        double lam = Math.max(0.0, lambda);
        double dmSum = 0.0;
        double resSum = 0.0;
        double[] terms = new double[n];
        double sumScale = 0.0;

        for (int i = 0; i < n; i++) {
            int a = actions[i];
            double dm = 0.0;
            for (int k = 0; k < targetProbs[i].length; k++) {
                dm += targetProbs[i][k] * predictedRewards[i][k];
            }
            double w = targetProbs[i][a] / Math.max(1e-12, loggedProbs[i]);
            double wSq = w * w;
            double shrunkW = (lam / (lam + wSq)) * w;
            if (lam == 0.0) shrunkW = w;
            double res = shrunkW * (rewards[i] - predictedRewards[i][a]);
            terms[i] = dm + res;
            dmSum += dm;
            resSum += res;
            sumScale += w <= 1e-12 ? 1.0 : (shrunkW / w);
        }

        double est = (dmSum + resSum) / n;
        double ss = 0.0;
        for (double t : terms) {
            double d = t - est;
            ss += d * d;
        }
        double se = n > 1 ? Math.sqrt(ss / (n * (n - 1.0))) : 0.0;
        return new Result(est, se, sumScale / n, dmSum / n, resSum / n);
    }

    /**
     * Selects the optimal shrinkage parameter lambda via leave-one-out MSE proxy over a grid.
     */
    public static double selectLambda(int[] actions, double[] rewards, double[] loggedProbs,
                                      double[][] targetProbs, double[][] predictedRewards,
                                      double[] grid) {
        double bestLam = grid[0];
        double bestScore = Double.POSITIVE_INFINITY;
        int n = rewards.length;
        for (double lam : grid) {
            double varProxy = 0.0;
            double biasProxy = 0.0;
            for (int i = 0; i < n; i++) {
                int a = actions[i];
                double w = targetProbs[i][a] / Math.max(1e-12, loggedProbs[i]);
                double wSq = w * w;
                double sw = (lam / (lam + wSq)) * w;
                double r = rewards[i] - predictedRewards[i][a];
                varProxy += (sw * r) * (sw * r);
                biasProxy += Math.abs((w - sw) * r);
            }
            double mse = varProxy / (n * n) + (biasProxy / n) * (biasProxy / n);
            if (mse < bestScore) {
                bestScore = mse;
                bestLam = lam;
            }
        }
        return bestLam;
    }
}
