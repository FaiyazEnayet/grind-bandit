package com.grindbandit.inference;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Canonical 2x2 Difference-in-Differences (DiD) estimator with analytic
 * standard errors, confidence intervals, and p-value.
 */
public final class DifferenceInDifferences {

    public record DidResult(
            double controlPre,
            double controlPost,
            double treatedPre,
            double treatedPost,
            double controlDelta,
            double treatedDelta,
            double estimate,
            double standardError,
            double zStatistic,
            double pValue,
            double ciLower,
            double ciUpper) {
    }

    private DifferenceInDifferences() {
    }

    public static DidResult estimate(
            double[] controlPre,
            double[] controlPost,
            double[] treatedPre,
            double[] treatedPost) {
        MathGuards.requireNonEmpty(controlPre, "controlPre");
        MathGuards.requireNonEmpty(controlPost, "controlPost");
        MathGuards.requireNonEmpty(treatedPre, "treatedPre");
        MathGuards.requireNonEmpty(treatedPost, "treatedPost");

        double cPre = DescriptiveStats.mean(controlPre);
        double cPost = DescriptiveStats.mean(controlPost);
        double tPre = DescriptiveStats.mean(treatedPre);
        double tPost = DescriptiveStats.mean(treatedPost);
        double cDelta = cPost - cPre;
        double tDelta = tPost - tPre;
        double did = tDelta - cDelta;

        double varSum = safeVar(controlPre) / controlPre.length
                + safeVar(controlPost) / controlPost.length
                + safeVar(treatedPre) / treatedPre.length
                + safeVar(treatedPost) / treatedPost.length;
        double se = Math.sqrt(Math.max(0.0, varSum));
        double z = se <= 1e-15 ? 0.0 : did / se;
        double pVal = se <= 1e-15 ? (did == 0.0 ? 1.0 : 0.0) : 2.0 * (1.0 - SpecialFunctions.normCdf(Math.abs(z)));
        double[] ci = DescriptiveStats.normalCi95(did, se);
        return new DidResult(cPre, cPost, tPre, tPost, cDelta, tDelta, did, se, z, pVal, ci[0], ci[1]);
    }

    private static double safeVar(double[] v) {
        return v.length < 2 ? 0.0 : DescriptiveStats.sampleVariance(v);
    }
}
