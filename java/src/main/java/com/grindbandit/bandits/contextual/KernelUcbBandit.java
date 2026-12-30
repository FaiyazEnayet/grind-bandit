package com.grindbandit.bandits.contextual;

import com.grindbandit.linalg.DenseMatrix;
import com.grindbandit.linalg.DenseVector;

import java.util.ArrayList;
import java.util.List;

/**
 * RBF-kernelized contextual UCB bandit with bounded memory replay window
 * for nonlinear reward surfaces.
 */
public final class KernelUcbBandit {

    private final int numArms;
    private final double gamma;
    private final double lambda;
    private final double beta;
    private final int maxHistoryPerArm;
    private final List<List<double[]>> contexts = new ArrayList<>();
    private final List<List<Double>> rewards = new ArrayList<>();

    public KernelUcbBandit(int numArms, double gamma, double lambda, double beta, int maxHistoryPerArm) {
        this.numArms = numArms;
        this.gamma = gamma;
        this.lambda = lambda;
        this.beta = beta;
        this.maxHistoryPerArm = Math.max(10, maxHistoryPerArm);
        for (int a = 0; a < numArms; a++) {
            contexts.add(new ArrayList<>());
            rewards.add(new ArrayList<>());
        }
    }

    public int selectArm(double[] context) {
        int bestArm = 0;
        double bestUcb = Double.NEGATIVE_INFINITY;
        for (int a = 0; a < numArms; a++) {
            double ucb = computeUcb(a, context);
            if (ucb > bestUcb) {
                bestUcb = ucb;
                bestArm = a;
            }
        }
        return bestArm;
    }

    public void update(int arm, double[] context, double reward) {
        List<double[]> armCtx = contexts.get(arm);
        List<Double> armRew = rewards.get(arm);
        if (armCtx.size() >= maxHistoryPerArm) {
            armCtx.remove(0);
            armRew.remove(0);
        }
        armCtx.add(context.clone());
        armRew.add(reward);
    }

    public double computeUcb(int arm, double[] context) {
        List<double[]> armCtx = contexts.get(arm);
        List<Double> armRew = rewards.get(arm);
        int n = armCtx.size();
        if (n == 0) {
            return beta;
        }
        double[][] kData = new double[n][n];
        double[] kStar = new double[n];
        double[] y = new double[n];

        for (int i = 0; i < n; i++) {
            kStar[i] = rbf(context, armCtx.get(i));
            y[i] = armRew.get(i);
            for (int j = 0; j < n; j++) {
                double val = rbf(armCtx.get(i), armCtx.get(j));
                if (i == j) val += lambda;
                kData[i][j] = val;
            }
        }
        DenseMatrix KInv = DenseMatrix.fromArray(kData).inverse();
        double[] alpha = KInv.multiply(DenseVector.wrapCopy(y)).toArray();
        double[] KInvKStar = KInv.multiply(DenseVector.wrapCopy(kStar)).toArray();
        double mean = dot(kStar, alpha);
        double var = Math.max(0.0, 1.0 - dot(kStar, KInvKStar));
        return mean + beta * Math.sqrt(var);
    }

    private double rbf(double[] a, double[] b) {
        double sq = 0.0;
        for (int i = 0; i < a.length; i++) {
            double d = a[i] - b[i];
            sq += d * d;
        }
        return Math.exp(-gamma * sq);
    }

    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            s += a[i] * b[i];
        }
        return s;
    }
}
