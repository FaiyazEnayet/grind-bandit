package com.grindbandit.information;

/**
 * Divergence and similarity measures between discrete probability distributions:
 * Shannon entropy, KL divergence, Jensen-Shannon divergence, Hellinger distance,
 * Bhattacharyya coefficient, and 1D Wasserstein (Earth Mover's) distance.
 */
public final class DistributionDivergence {

    private DistributionDivergence() {}

    public static double shannonEntropy(double[] p) {
        double h = 0.0;
        for (double pi : p) {
            if (pi > 1e-15) {
                h -= pi * Math.log(pi);
            }
        }
        return h;
    }

    public static double klDivergence(double[] p, double[] q) {
        double kl = 0.0;
        for (int i = 0; i < p.length; i++) {
            if (p[i] > 1e-15) {
                double qi = Math.max(1e-15, q[i]);
                kl += p[i] * Math.log(p[i] / qi);
            }
        }
        return kl;
    }

    public static double jensenShannonDivergence(double[] p, double[] q) {
        double[] m = new double[p.length];
        for (int i = 0; i < p.length; i++) {
            m[i] = 0.5 * (p[i] + q[i]);
        }
        return 0.5 * (klDivergence(p, m) + klDivergence(q, m));
    }

    public static double hellingerDistance(double[] p, double[] q) {
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            double d = Math.sqrt(Math.max(0.0, p[i])) - Math.sqrt(Math.max(0.0, q[i]));
            sum += d * d;
        }
        return Math.sqrt(0.5 * sum);
    }

    public static double bhattacharyyaCoefficient(double[] p, double[] q) {
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            sum += Math.sqrt(Math.max(0.0, p[i]) * Math.max(0.0, q[i]));
        }
        return Math.max(0.0, Math.min(1.0, sum));
    }

    public static double totalVariationDistance(double[] p, double[] q) {
        double sum = 0.0;
        for (int i = 0; i < p.length; i++) {
            sum += Math.abs(p[i] - q[i]);
        }
        return 0.5 * sum;
    }

    public static double wasserstein1D(double[] p, double[] q) {
        double cdfP = 0.0;
        double cdfQ = 0.0;
        double dist = 0.0;
        for (int i = 0; i < p.length; i++) {
            cdfP += p[i];
            cdfQ += q[i];
            dist += Math.abs(cdfP - cdfQ);
        }
        return dist;
    }
}
