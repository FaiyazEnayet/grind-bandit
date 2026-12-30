package com.grindbandit.policies.wrappers;

/**
 * Combines probability distributions from multiple constituent policies using
 * weighted linear mixture pooling or geometric (product-of-experts) pooling.
 */
public final class PolicyEnsembleVoter {

    private PolicyEnsembleVoter() {}

    public static double[] linearPool(double[][] policyProbs, double[] weights) {
        int m = policyProbs.length;
        int k = policyProbs[0].length;
        double[] out = new double[k];
        double wSum = 0.0;
        for (int j = 0; j < m; j++) {
            double w = Math.max(0.0, weights[j]);
            wSum += w;
            for (int i = 0; i < k; i++) {
                out[i] += w * policyProbs[j][i];
            }
        }
        if (wSum <= 1e-15) {
            double u = 1.0 / k;
            for (int i = 0; i < k; i++) out[i] = u;
            return out;
        }
        double total = 0.0;
        for (int i = 0; i < k; i++) {
            out[i] /= wSum;
            total += out[i];
        }
        for (int i = 0; i < k; i++) out[i] /= total;
        return out;
    }

    public static double[] geometricPool(double[][] policyProbs, double[] weights) {
        int m = policyProbs.length;
        int k = policyProbs[0].length;
        double[] logP = new double[k];
        double wSum = 0.0;
        for (int j = 0; j < m; j++) wSum += Math.max(0.0, weights[j]);
        if (wSum <= 1e-15) wSum = 1.0;

        for (int j = 0; j < m; j++) {
            double w = Math.max(0.0, weights[j]) / wSum;
            for (int i = 0; i < k; i++) {
                logP[i] += w * Math.log(Math.max(1e-12, policyProbs[j][i]));
            }
        }
        return SoftmaxTuner.softmax(logP, 1.0);
    }
}
