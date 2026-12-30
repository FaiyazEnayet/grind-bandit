package com.grindbandit.ope;

/**
 * Predeclared identifiability gates and estimator constants matching
 * {@code ope_diagnostics.py}, {@code ope_estimators.py}, and
 * {@code ope_policy_learning.py} verbatim.
 */
public final class OpeConstants {

    public static final int MIN_ROWS = 30;
    public static final double MAX_MC_REL_ERROR = 0.10;
    public static final double WEIGHT_CAP = 20.0;
    public static final double MAX_WEIGHT = 50.0;
    public static final double MIN_ESS_FRACTION = 0.10;
    public static final int[] WEIGHT_PERCENTILES = {50, 90, 95, 99};

    public static final double PROBABILITY_TOLERANCE = 1e-9;
    public static final double RECORDED_PROPENSITY_TOLERANCE = 1e-6;
    public static final double CANDIDATE_SUM_TOLERANCE = 1e-6;
    public static final double CONSTANT_FEATURE_TOLERANCE = 1e-12;

    public static final double Z_BOUND = 3.0;
    public static final double CI_Z = 1.959963984540054;
    public static final double CONFIDENCE_LEVEL = 0.95;
    public static final double DEFAULT_PROPENSITY_CLIP = 0.01;
    public static final int DEFAULT_FOLDS = 5;
    public static final double TRIM_PERCENTILE = 95.0;

    public static final int MIN_SPLIT_ROWS = 30;
    public static final int MIN_EVAL_CLUSTERS = 10;
    public static final double DEFAULT_TEMPERATURE = 1.0;
    public static final double DEFAULT_PENALTY = 0.01;
    public static final double DEFAULT_MARGIN = 0.0;
    public static final double DEFAULT_RIDGE_LAMBDA = 1.0;
    public static final int DEFAULT_ITERATIONS = 300;
    public static final double DEFAULT_LEARNING_RATE = 0.1;
    public static final double DEFAULT_LEARN_FRACTION = 0.5;

    private OpeConstants() {
    }
}
