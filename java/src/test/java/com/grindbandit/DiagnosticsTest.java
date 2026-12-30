package com.grindbandit;

import com.grindbandit.diagnostics.CalibrationDriftMonitor;
import com.grindbandit.diagnostics.LatencyProfiler;
import com.grindbandit.diagnostics.NumericalStabilityChecker;
import com.grindbandit.diagnostics.PropensityShiftDetector;

/**
 * Unit tests for com.grindbandit.diagnostics monitoring classes.
 */
public final class DiagnosticsTest {

    public static void runAll() {
        testPropensityShiftDetector();
        testLatencyProfiler();
        testNumericalStabilityChecker();
        testCalibrationDriftMonitor();
    }

    private static void testPropensityShiftDetector() {
        double[] ref = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
        double[] shifted = {0.8, 0.85, 0.9, 0.92, 0.95, 0.88, 0.91, 0.99};
        PropensityShiftDetector.ShiftReport same = PropensityShiftDetector.compare(ref, ref, 5);
        TestAssert.assertNear(0.0, same.psi, 1e-12, "Zero PSI for identical distributions");
        TestAssert.assertEquals("LOW", same.severity, "Low severity");

        PropensityShiftDetector.ShiftReport diff = PropensityShiftDetector.compare(ref, shifted, 5);
        TestAssert.assertTrue(diff.psi > 0.25, "High PSI on shifted distribution");
        TestAssert.assertEquals("HIGH", diff.severity, "High severity");
    }

    private static void testLatencyProfiler() {
        LatencyProfiler profiler = new LatencyProfiler(16);
        for (int i = 1; i <= 100; i++) {
            profiler.recordMicros(i);
        }
        LatencyProfiler.Summary s = profiler.summarize();
        TestAssert.assertEquals(100, s.count, "Sample count");
        TestAssert.assertNear(50.5, s.meanMicros, 1e-12, "Mean latency");
        TestAssert.assertTrue(s.p95Micros >= 94.0, "p95 near 95");
        TestAssert.assertNear(100.0, s.maxMicros, 1e-12, "Max latency");
        profiler.reset();
        TestAssert.assertEquals(0, profiler.summarize().count, "Reset clears samples");
    }

    private static void testNumericalStabilityChecker() {
        NumericalStabilityChecker.HealthReport clean =
                NumericalStabilityChecker.inspect(new double[]{1.0, 2.0, 5.0});
        TestAssert.assertTrue(clean.allFinite, "Clean array finite");
        TestAssert.assertNear(4.0, clean.dynamicRange, 1e-12, "Dynamic range");

        NumericalStabilityChecker.HealthReport dirty =
                NumericalStabilityChecker.inspect(new double[]{1.0, Double.NaN, Double.POSITIVE_INFINITY});
        TestAssert.assertFalse(dirty.allFinite, "Detects non-finite");
        TestAssert.assertEquals(1, dirty.nanCount, "One NaN");
        TestAssert.assertEquals(1, dirty.infCount, "One Inf");

        TestAssert.assertTrue(NumericalStabilityChecker.isProbabilitySimplex(
                new double[]{0.2, 0.3, 0.5}, 1e-9), "Valid simplex");
        TestAssert.assertNear(1000.0 + Math.log(2.0),
                NumericalStabilityChecker.stableLogSumExp(new double[]{1000.0, 1000.0}),
                1e-9, "Overflow-safe logSumExp");
    }

    private static void testCalibrationDriftMonitor() {
        CalibrationDriftMonitor mon = new CalibrationDriftMonitor(0.10, 0.50, 0.05, 0.10);
        for (int i = 0; i < 20; i++) {
            mon.update(0.9, 0.0);
        }
        TestAssert.assertTrue(mon.isBrierDrifted(), "Detects Brier drift");
        TestAssert.assertTrue(mon.isBiasDrifted(), "Detects mean prediction drift");
        TestAssert.assertNear(0.81, mon.currentBrier(), 1e-12, "Exact Brier value");
        mon.reset();
        TestAssert.assertEquals(0L, mon.observationCount(), "Reset clears count");
    }
}
