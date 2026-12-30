package com.grindbandit.causal;

import com.grindbandit.math.MathGuards;
import com.grindbandit.models.RidgeRegressionModel;

/**
 * Meta-learners for Conditional Average Treatment Effects (CATE):
 * T-Learner (separate outcome models per arm) and S-Learner (single model with
 * treatment indicator feature).
 */
public final class HeterogeneousEffects {

    private HeterogeneousEffects() {
    }

    public static final class TLearner {
        private final double l2Lambda;
        private RidgeRegressionModel mu0;
        private RidgeRegressionModel mu1;
        private boolean fitted;

        public TLearner(double l2Lambda) {
            this.l2Lambda = MathGuards.requireNonNegative(l2Lambda, "l2Lambda");
        }

        public TLearner fit(double[][] x, double[] treatment, double[] outcome) {
            MathGuards.requireSameLength(treatment, outcome, "treatment", "outcome");
            int c0 = 0;
            int c1 = 0;
            for (double t : treatment) {
                if (t == 1.0) {
                    c1++;
                } else {
                    c0++;
                }
            }
            if (c0 == 0 || c1 == 0) {
                throw new IllegalArgumentException("Both treatment groups must be non-empty");
            }
            double[][] x0 = new double[c0][];
            double[] y0 = new double[c0];
            double[][] x1 = new double[c1][];
            double[] y1 = new double[c1];
            int p0 = 0;
            int p1 = 0;
            for (int i = 0; i < treatment.length; i++) {
                if (treatment[i] == 1.0) {
                    x1[p1] = x[i];
                    y1[p1] = outcome[i];
                    p1++;
                } else {
                    x0[p0] = x[i];
                    y0[p0] = outcome[i];
                    p0++;
                }
            }
            this.mu0 = new RidgeRegressionModel(l2Lambda, true).fit(x0, y0);
            this.mu1 = new RidgeRegressionModel(l2Lambda, true).fit(x1, y1);
            this.fitted = true;
            return this;
        }

        public double predictCate(double[] x) {
            if (!fitted) {
                throw new IllegalStateException("TLearner has not been fitted");
            }
            return mu1.predictRow(x) - mu0.predictRow(x);
        }

        public double[] predictCate(double[][] x) {
            double[] out = new double[x.length];
            for (int i = 0; i < x.length; i++) {
                out[i] = predictCate(x[i]);
            }
            return out;
        }
    }

    public static final class SLearner {
        private final double l2Lambda;
        private RidgeRegressionModel model;
        private int featureDim;
        private boolean fitted;

        public SLearner(double l2Lambda) {
            this.l2Lambda = MathGuards.requireNonNegative(l2Lambda, "l2Lambda");
        }

        public SLearner fit(double[][] x, double[] treatment, double[] outcome) {
            MathGuards.requireSameLength(treatment, outcome, "treatment", "outcome");
            int n = x.length;
            this.featureDim = x[0].length;
            double[][] aug = new double[n][featureDim + 1];
            for (int i = 0; i < n; i++) {
                System.arraycopy(x[i], 0, aug[i], 0, featureDim);
                aug[i][featureDim] = treatment[i];
            }
            this.model = new RidgeRegressionModel(l2Lambda, true).fit(aug, outcome);
            this.fitted = true;
            return this;
        }

        public double predictCate(double[] x) {
            if (!fitted) {
                throw new IllegalStateException("SLearner has not been fitted");
            }
            double[] with0 = new double[featureDim + 1];
            double[] with1 = new double[featureDim + 1];
            System.arraycopy(x, 0, with0, 0, featureDim);
            System.arraycopy(x, 0, with1, 0, featureDim);
            with0[featureDim] = 0.0;
            with1[featureDim] = 1.0;
            return model.predictRow(with1) - model.predictRow(with0);
        }

        public double[] predictCate(double[][] x) {
            double[] out = new double[x.length];
            for (int i = 0; i < x.length; i++) {
                out[i] = predictCate(x[i]);
            }
            return out;
        }
    }
}
