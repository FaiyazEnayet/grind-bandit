package com.grindbandit.stats.distributions;

import com.grindbandit.math.special.SpecialFunctions;
import java.util.Random;

/** Weibull distribution for time-to-churn and hazard modeling. */
public final class WeibullDist implements ContinuousDistribution {
    private final double shapeK;
    private final double scaleLambda;

    public WeibullDist(double shapeK, double scaleLambda) {
        if (shapeK <= 0.0 || scaleLambda <= 0.0) throw new IllegalArgumentException("shape/scale must be positive");
        this.shapeK = shapeK;
        this.scaleLambda = scaleLambda;
    }

    @Override public double pdf(double x) {
        if (x < 0.0) return 0.0;
        double r = x / scaleLambda;
        return (shapeK / scaleLambda) * Math.pow(r, shapeK - 1.0) * Math.exp(-Math.pow(r, shapeK));
    }

    @Override public double logPdf(double x) {
        double p = pdf(x);
        return p > 0.0 ? Math.log(p) : Double.NEGATIVE_INFINITY;
    }

    @Override public double cdf(double x) {
        if (x <= 0.0) return 0.0;
        return 1.0 - Math.exp(-Math.pow(x / scaleLambda, shapeK));
    }

    @Override public double mean() {
        return scaleLambda * Math.exp(SpecialFunctions.logGamma(1.0 + 1.0 / shapeK));
    }

    @Override public double variance() {
        double g1 = Math.exp(SpecialFunctions.logGamma(1.0 + 1.0 / shapeK));
        double g2 = Math.exp(SpecialFunctions.logGamma(1.0 + 2.0 / shapeK));
        return scaleLambda * scaleLambda * (g2 - g1 * g1);
    }

    @Override public double sample(Random rng) {
        double u = Math.max(1e-12, rng.nextDouble());
        return scaleLambda * Math.pow(-Math.log(u), 1.0 / shapeK);
    }
}
