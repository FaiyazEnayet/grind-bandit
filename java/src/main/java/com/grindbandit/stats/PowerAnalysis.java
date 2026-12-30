package com.grindbandit.stats;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Sample-size and statistical power calculations for online bandit A/B tests
 * and offline evaluation experiments.
 */
public final class PowerAnalysis {

    public record SampleSizePlan(
            String testType,
            int sampleSizePerArm,
            double effectSize,
            double alpha,
            double power,
            boolean twoSided) {
    }

    private PowerAnalysis() {
    }

    public static SampleSizePlan twoProportionSampleSize(
            double pBaseline,
            double mdeAbsolute,
            double alpha,
            double power,
            boolean twoSided) {
        MathGuards.requireOpenInterval(pBaseline, 0.0, 1.0, "pBaseline");
        MathGuards.requireOpenInterval(pBaseline + mdeAbsolute, 0.0, 1.0, "pTreatment");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        MathGuards.requireOpenInterval(power, 0.0, 1.0, "power");
        if (Math.abs(mdeAbsolute) < 1e-9) {
            throw new IllegalArgumentException("mdeAbsolute must be non-zero");
        }
        double p2 = pBaseline + mdeAbsolute;
        double pBar = 0.5 * (pBaseline + p2);
        double zAlpha = SpecialFunctions.normInv(twoSided ? 1.0 - 0.5 * alpha : 1.0 - alpha);
        double zBeta = SpecialFunctions.normInv(power);
        double num = Math.pow(
                zAlpha * Math.sqrt(2.0 * pBar * (1.0 - pBar))
                        + zBeta * Math.sqrt(pBaseline * (1.0 - pBaseline) + p2 * (1.0 - p2)),
                2.0);
        int n = (int) Math.ceil(num / (mdeAbsolute * mdeAbsolute));
        return new SampleSizePlan("two_proportion_z", Math.max(1, n), mdeAbsolute, alpha, power, twoSided);
    }

    public static SampleSizePlan twoMeanSampleSize(
            double cohensD,
            double alpha,
            double power,
            boolean twoSided) {
        MathGuards.requireFinite(cohensD, "cohensD");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        MathGuards.requireOpenInterval(power, 0.0, 1.0, "power");
        double d = Math.abs(cohensD);
        if (d < 1e-9) {
            throw new IllegalArgumentException("cohensD must be non-zero");
        }
        double zAlpha = SpecialFunctions.normInv(twoSided ? 1.0 - 0.5 * alpha : 1.0 - alpha);
        double zBeta = SpecialFunctions.normInv(power);
        int n = (int) Math.ceil(2.0 * Math.pow((zAlpha + zBeta) / d, 2.0));
        return new SampleSizePlan("two_mean_normal", Math.max(2, n), d, alpha, power, twoSided);
    }

    public static double twoProportionPower(
            double pBaseline,
            double mdeAbsolute,
            int nPerArm,
            double alpha,
            boolean twoSided) {
        MathGuards.requireOpenInterval(pBaseline, 0.0, 1.0, "pBaseline");
        MathGuards.requireOpenInterval(pBaseline + mdeAbsolute, 0.0, 1.0, "pTreatment");
        MathGuards.requirePositiveInt(nPerArm, "nPerArm");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        double p2 = pBaseline + mdeAbsolute;
        double seNull = Math.sqrt(2.0 * (0.5 * (pBaseline + p2)) * (1.0 - 0.5 * (pBaseline + p2)) / nPerArm);
        double seAlt = Math.sqrt((pBaseline * (1.0 - pBaseline) + p2 * (1.0 - p2)) / nPerArm);
        double zAlpha = SpecialFunctions.normInv(twoSided ? 1.0 - 0.5 * alpha : 1.0 - alpha);
        double delta = Math.abs(mdeAbsolute);
        double power = 1.0 - SpecialFunctions.normCdf((zAlpha * seNull - delta) / seAlt);
        if (twoSided) {
            power += SpecialFunctions.normCdf((-zAlpha * seNull - delta) / seAlt);
        }
        return MathGuards.clamp(power, 0.0, 1.0);
    }

    public static double minimumDetectableEffectTwoMean(
            double stdDev,
            int nPerArm,
            double alpha,
            double power,
            boolean twoSided) {
        MathGuards.requirePositive(stdDev, "stdDev");
        MathGuards.requirePositiveInt(nPerArm, "nPerArm");
        MathGuards.requireOpenInterval(alpha, 0.0, 1.0, "alpha");
        MathGuards.requireOpenInterval(power, 0.0, 1.0, "power");
        double zAlpha = SpecialFunctions.normInv(twoSided ? 1.0 - 0.5 * alpha : 1.0 - alpha);
        double zBeta = SpecialFunctions.normInv(power);
        return (zAlpha + zBeta) * stdDev * Math.sqrt(2.0 / nPerArm);
    }
}
