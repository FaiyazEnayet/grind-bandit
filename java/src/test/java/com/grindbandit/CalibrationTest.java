package com.grindbandit;

import com.grindbandit.calibration.AdaptiveBinningEce;
import com.grindbandit.calibration.BetaCalibrator;
import com.grindbandit.calibration.CalibrationCurveComparator;
import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.IsotonicCalibrator;
import com.grindbandit.calibration.PlattScaler;
import com.grindbandit.calibration.TemperatureScaler;
import com.grindbandit.calibration.WeightDiagnostics;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.SpecialFunctions;

/**
 * Comprehensive tests for all probability calibration diagnostics and post-hoc calibrators.
 */
public final class CalibrationTest {

    private CalibrationTest() {
    }

    public static void runAll() {
        testBrierLogLossEce();
        testWeightDiagnostics();
        testPlattScaler();
        testIsotonicCalibrator();
        testTemperatureScaler();
        testBetaCalibrator();
        testAdaptiveBinningAndMurphy();
        testCalibrationCurveComparator();
    }

    private static void testBrierLogLossEce() {
        double[] probs = {0.1, 0.2, 0.8, 0.9};
        double[] y = {0.0, 0.0, 1.0, 1.0};
        CalibrationSummary s = CalibrationDiagnostics.evaluateCalibration(probs, y, 4, 1e-12);
        TestAssert.assertNear(0.025, s.brierScore(), 1e-12, "brier exact");
        TestAssert.assertTrue(s.logLoss() > 0.0 && s.logLoss() < 0.2, "low logloss");
        TestAssert.assertInRange(s.ece(), 0.0, 0.2, "low ece");
        TestAssert.assertTrue(s.mce() >= s.ece() - 1e-12, "mce >= ece");

        double[] perfectP = {0.0, 1.0, 1.0, 0.0};
        double[] perfectY = {0.0, 1.0, 1.0, 0.0};
        CalibrationSummary ps = CalibrationDiagnostics.evaluateCalibration(perfectP, perfectY, 5, 1e-12);
        TestAssert.assertNear(0.0, ps.brierScore(), 1e-15, "perfect brier");
        TestAssert.assertNear(0.0, ps.ece(), 1e-15, "perfect ece");
        TestAssert.assertNear(0.0, ps.mce(), 1e-15, "perfect mce");
    }

    private static void testWeightDiagnostics() {
        WeightDiagnostics wd = CalibrationDiagnostics.diagnoseImportanceWeights(new double[]{1.0, 1.0, 1.0, 1.0});
        TestAssert.assertNear(4.0, wd.effectiveSampleSize(), 1e-12, "uniform ESS");
        TestAssert.assertNear(1.0, wd.essRatio(), 1e-12, "uniform essRatio");
        WeightDiagnostics skewed = CalibrationDiagnostics.diagnoseImportanceWeights(new double[]{10.0, 0.1, 0.1, 0.1});
        TestAssert.assertTrue(skewed.effectiveSampleSize() < 1.2, "skewed ESS small");
        TestAssert.assertTrue(skewed.maxWeight() >= 10.0 - 1e-12, "max weight");
    }

    private static void testPlattScaler() {
        DeterministicRng rng = new DeterministicRng(101L);
        int n = 120;
        double[] probs = new double[n];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            double z = rng.nextGaussian() * 2.5;
            probs[i] = SpecialFunctions.sigmoid(z);
            y[i] = rng.nextDouble() < SpecialFunctions.sigmoid(0.7 * z + 0.3) ? 1.0 : 0.0;
        }
        PlattScaler.FitResult fit = PlattScaler.fit(probs, y);
        PlattScaler scaler = new PlattScaler(fit.slope(), fit.intercept());
        double pLo = scaler.transform(0.05, 1e-12);
        double pHi = scaler.transform(0.95, 1e-12);
        TestAssert.assertInRange(pLo, 0.0, 1.0, "platt low in [0,1]");
        TestAssert.assertInRange(pHi, 0.0, 1.0, "platt high in [0,1]");
        TestAssert.assertTrue(pHi > pLo, "platt monotone");
    }

    private static void testIsotonicCalibrator() {
        double[] scores = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        double[] labels = {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0};
        IsotonicCalibrator cal = new IsotonicCalibrator().fit(scores, labels);
        double prev = -1.0;
        for (double s = 0.0; s <= 1.0; s += 0.1) {
            double p = cal.predict(s);
            TestAssert.assertInRange(p, 0.0, 1.0, "iso in [0,1]");
            TestAssert.assertTrue(p >= prev - 1e-12, "iso monotone non-decreasing");
            prev = p;
        }
        TestAssert.assertTrue(cal.knotCount() >= 2, "iso knots");
    }

    private static void testTemperatureScaler() {
        DeterministicRng rng = new DeterministicRng(202L);
        int n = 200;
        double[] logits = new double[n];
        double[] labels = new double[n];
        for (int i = 0; i < n; i++) {
            double trueLogit = rng.nextGaussian() * 1.5;
            // Overconfident logits (scaled by 3x)
            logits[i] = 3.0 * trueLogit;
            labels[i] = rng.nextDouble() < SpecialFunctions.sigmoid(trueLogit) ? 1.0 : 0.0;
        }
        TemperatureScaler ts = new TemperatureScaler().fit(logits, labels);
        TestAssert.assertTrue(ts.temperature() > 1.5, "recovers T > 1 for overconfident logits");
        TestAssert.assertTrue(ts.logLossAfter() <= ts.logLossBefore() + 1e-12, "improves NLL");
    }

    private static void testBetaCalibrator() {
        DeterministicRng rng = new DeterministicRng(303L);
        int n = 150;
        double[] probs = new double[n];
        double[] labels = new double[n];
        for (int i = 0; i < n; i++) {
            double z = rng.nextGaussian() * 1.8;
            probs[i] = SpecialFunctions.sigmoid(z * 1.5);
            labels[i] = rng.nextDouble() < SpecialFunctions.sigmoid(z) ? 1.0 : 0.0;
        }
        BetaCalibrator bc = new BetaCalibrator().fit(probs, labels, 0.1, 200, 1e-3);
        double[] calibrated = bc.predict(probs);
        for (double p : calibrated) {
            TestAssert.assertInRange(p, 0.0, 1.0, "beta calibrated in [0,1]");
        }
    }

    private static void testAdaptiveBinningAndMurphy() {
        double[] p = {0.05, 0.1, 0.15, 0.2, 0.45, 0.5, 0.55, 0.8, 0.85, 0.95};
        double[] y = {0, 0, 0, 1, 0, 1, 1, 1, 1, 1};
        AdaptiveBinningEce.AdaptiveSummary as = AdaptiveBinningEce.evaluate(p, y, 5);
        TestAssert.assertEquals(5, as.bins().size(), "5 adaptive bins");
        TestAssert.assertInRange(as.adaptiveEce(), 0.0, 1.0, "adaptive ECE bounds");
        TestAssert.assertTrue(as.rmsce() >= as.adaptiveEce() - 1e-12, "RMSCE >= ECE");

        AdaptiveBinningEce.BrierDecomposition dec = AdaptiveBinningEce.brierDecomposition(p, y, 5);
        TestAssert.assertInRange(dec.uncertainty(), 0.0, 0.25, "uncertainty <= 0.25");
        TestAssert.assertTrue(dec.reliability() >= 0.0, "reliability >= 0");
        TestAssert.assertTrue(dec.resolution() >= 0.0, "resolution >= 0");
    }

    private static void testCalibrationCurveComparator() {
        double[] good = {0.05, 0.1, 0.9, 0.95, 0.1, 0.85, 0.05, 0.9, 0.15, 0.9};
        double[] bad = {0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
        double[] y = {0, 0, 1, 1, 0, 1, 0, 1, 0, 1};
        CalibrationCurveComparator.ComparisonReport rep =
                CalibrationCurveComparator.compare(good, bad, y, 2, 100, 0.05, 42L);
        TestAssert.assertTrue(rep.brier().deltaAMinusB() < 0.0, "good model lower brier");
        TestAssert.assertTrue(rep.logLoss().deltaAMinusB() < 0.0, "good model lower logloss");
    }
}
