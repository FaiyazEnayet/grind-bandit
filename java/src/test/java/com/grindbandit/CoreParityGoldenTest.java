package com.grindbandit;

import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.WeightDiagnostics;
import com.grindbandit.model.LoggedRow;
import com.grindbandit.ope.EstimatorResult;
import com.grindbandit.ope.OpeEstimators;
import com.grindbandit.policies.wrappers.SoftmaxTuner;
import java.util.List;
import java.util.Map;

/**
 * Golden-value parity assertions locking Java math, calibration, and OPE
 * estimator outputs to Grind Bandit's Python reference implementations.
 */
public final class CoreParityGoldenTest {

    private CoreParityGoldenTest() {}

    public static void runAll() {
        testSoftmaxGolden();
        testCalibrationGolden();
        testWeightDiagnosticsGolden();
        testOpeGolden();
    }

    private static void testSoftmaxGolden() {
        double[] probs = SoftmaxTuner.softmax(new double[]{1.0, 2.0, 3.0}, 1.0);
        double e1 = Math.exp(1.0);
        double e2 = Math.exp(2.0);
        double e3 = Math.exp(3.0);
        double denom = e1 + e2 + e3;
        TestAssert.assertNear(e1 / denom, probs[0], 1e-12, "Softmax p0 golden");
        TestAssert.assertNear(e2 / denom, probs[1], 1e-12, "Softmax p1 golden");
        TestAssert.assertNear(e3 / denom, probs[2], 1e-12, "Softmax p2 golden");
    }

    private static void testCalibrationGolden() {
        double[] probs = {0.2, 0.8, 0.4, 0.9};
        double[] labels = {0.0, 1.0, 0.0, 1.0};
        double expectedBrier = (0.04 + 0.04 + 0.16 + 0.01) / 4.0;
        double brier = CalibrationDiagnostics.computeBrierScore(probs, labels);
        TestAssert.assertNear(expectedBrier, brier, 1e-12, "Exact Brier golden");

        double expectedLl = -(Math.log(0.8) + Math.log(0.8) + Math.log(0.6) + Math.log(0.9)) / 4.0;
        double ll = CalibrationDiagnostics.computeLogLoss(probs, labels, 1e-12);
        TestAssert.assertNear(expectedLl, ll, 1e-12, "Exact binary log-loss golden");

        CalibrationSummary summary = CalibrationDiagnostics.evaluateCalibration(probs, labels, 10, 1e-12);
        TestAssert.assertNear(expectedBrier, summary.brierScore(), 1e-12, "Summary Brier matches");
        TestAssert.assertInRange(summary.ece(), 0.0, 1.0, "Summary ECE bounded");
    }

    private static void testWeightDiagnosticsGolden() {
        WeightDiagnostics uni = CalibrationDiagnostics.diagnoseImportanceWeights(new double[]{1.0, 1.0, 1.0, 1.0});
        TestAssert.assertNear(4.0, uni.effectiveSampleSize(), 1e-12, "Uniform ESS = n");

        WeightDiagnostics skewed = CalibrationDiagnostics.diagnoseImportanceWeights(new double[]{3.0, 1.0});
        TestAssert.assertNear(1.6, skewed.effectiveSampleSize(), 1e-12, "Skewed ESS = 16/10 = 1.6");
    }

    private static void testOpeGolden() {
        List<LoggedRow> rows = List.of(
                new LoggedRow("t1", "r1", "A", 0.5, 0.7, 1.0, 1.0, 2.0),
                new LoggedRow("t2", "r2", "B", 0.5, 0.3, 0.0, 1.0, 2.0),
                new LoggedRow("t3", "r3", "A", 0.5, 0.7, 1.0, 1.0, 2.0),
                new LoggedRow("t4", "r4", "B", 0.5, 0.3, 0.5, 1.0, 2.0)
        );
        Map<String, Double> target = Map.of("A", 0.7, "B", 0.3);

        EstimatorResult ips = OpeEstimators.ips(rows, target);
        double expectedIps = (1.4 * 1.0 + 0.6 * 0.0 + 1.4 * 1.0 + 0.6 * 0.5) / 4.0;
        TestAssert.assertNear(expectedIps, ips.value(), 1e-12, "Exact IPS golden");

        EstimatorResult snips = OpeEstimators.snips(rows, target);
        TestAssert.assertNear(expectedIps, snips.value(), 1e-12, "Exact SNIPS golden");

        TestAssert.assertFinite(ips.value(), "IPS finite");
        TestAssert.assertFinite(snips.value(), "SNIPS finite");
    }
}
