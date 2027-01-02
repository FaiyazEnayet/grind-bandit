package com.grindbandit;

/**
 * Standalone zero-dependency test runner executing all Java unit and property suites.
 */
public final class AllTests {

    private record Suite(String name, Runnable action) {
    }

    private AllTests() {
    }

    public static void main(String[] args) {
        TestAssert.resetCount();
        Suite[] suites = {
            new Suite("MathTest", MathTest::runAll),
            new Suite("StatsTest", StatsTest::runAll),
            new Suite("FeaturesTest", FeaturesTest::runAll),
            new Suite("OpeExtendedTest", OpeExtendedTest::runAll),
            new Suite("CalibrationTest", CalibrationTest::runAll),
            new Suite("LinalgTest", LinalgTest::runAll),
            new Suite("ModelsTest", ModelsTest::runAll),
            new Suite("MetricsDataEvalTest", MetricsDataEvalTest::runAll),
            new Suite("BanditsTest", BanditsTest::runAll),
            new Suite("StreamingOptimizationTest", StreamingOptimizationTest::runAll),
            new Suite("InferenceTest", InferenceTest::runAll),
            new Suite("SimulationStorageTest", SimulationStorageTest::runAll),
            new Suite("CausalTest", CausalTest::runAll),
            new Suite("TimeseriesTest", TimeseriesTest::runAll),
            new Suite("AnalyticsTest", AnalyticsTest::runAll),
            new Suite("PipelineIoTest", PipelineIoTest::runAll),
            new Suite("StateSerializerHardeningTest", StateSerializerHardeningTest::runAll),
            new Suite("SlateBanditsTest", SlateBanditsTest::runAll),
            new Suite("ContextualBanditsTest", ContextualBanditsTest::runAll),
            new Suite("ContextualInputValidationTest", ContextualInputValidationTest::runAll),
            new Suite("MlTest", MlTest::runAll),
            new Suite("ExperimentTest", ExperimentTest::runAll),
            new Suite("PolicyGuardsTest", PolicyGuardsTest::runAll),
            new Suite("SpecialMathTest", SpecialMathTest::runAll),
            new Suite("TextFormattingTest", TextFormattingTest::runAll),
            new Suite("OptimizationSimulationExtTest", OptimizationSimulationExtTest::runAll),
            new Suite("SchedulingTest", SchedulingTest::runAll),
            new Suite("DiagnosticsTest", DiagnosticsTest::runAll),
            new Suite("GraphTest", GraphTest::runAll),
            new Suite("RankingBayesianTest", RankingBayesianTest::runAll),
            new Suite("PrivacyPortfolioProbTest", PrivacyPortfolioProbTest::runAll),
            new Suite("UtilityPackagesTest", UtilityPackagesTest::runAll),
            new Suite("Wave2Test", Wave2Test::runAll),
            new Suite("Wave3Test", Wave3Test::runAll),
            new Suite("Wave4StatsOpeTest", Wave4StatsOpeTest::runAll),
            new Suite("Wave4EnvLinalgTest", Wave4EnvLinalgTest::runAll),
            new Suite("Wave4PolicyIoTest", Wave4PolicyIoTest::runAll),
            new Suite("Wave4SketchCalibTest", Wave4SketchCalibTest::runAll),
            new Suite("Wave4ExtendedTest", Wave4ExtendedTest::runAll),
            new Suite("Wave5DataPrepReportTest", Wave5DataPrepReportTest::runAll),
            new Suite("StressPropertyTest", StressPropertyTest::runAll),
            new Suite("BanditInvariantPropertyTest", BanditInvariantPropertyTest::runAll),
            new Suite("CoreParityGoldenTest", CoreParityGoldenTest::runAll),
            new Suite("EvaluationExtTest", EvaluationExtTest::runAll),
            new Suite("SvgExportTest", SvgExportTest::runAll)
        };

        int passed = 0;
        long startNs = System.nanoTime();
        for (Suite suite : suites) {
            long t0 = System.nanoTime();
            suite.action().run();
            double ms = (System.nanoTime() - t0) / 1e6;
            System.out.printf("PASS %-32s (%.1f ms)%n", suite.name(), ms);
            passed++;
        }
        double totalMs = (System.nanoTime() - startNs) / 1e6;
        System.out.printf("ALL %d SUITES PASSED (%d assertions, %.1f ms)%n",
                passed, TestAssert.assertionCount(), totalMs);
    }
}
