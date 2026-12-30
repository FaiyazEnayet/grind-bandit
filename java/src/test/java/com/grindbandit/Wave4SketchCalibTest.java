package com.grindbandit;

import com.grindbandit.calibration.bins.AdaptiveReliabilityBins;
import com.grindbandit.calibration.bins.BrierDecomposition;
import com.grindbandit.calibration.posthoc.BetaCalibration;
import com.grindbandit.calibration.posthoc.PlattScaling;
import com.grindbandit.calibration.posthoc.TemperatureScaling;
import com.grindbandit.calibration.posthoc.VectorScaling;
import com.grindbandit.data.sketch.BloomFilter;
import com.grindbandit.data.sketch.CountMinSketch;
import com.grindbandit.data.sketch.HyperLogLog;
import com.grindbandit.data.sketch.TDigestSketch;
import com.grindbandit.metrics.ranking.ExpectedReciprocalRank;
import com.grindbandit.metrics.ranking.MeanReciprocalRank;
import com.grindbandit.metrics.ranking.NdcgEvaluator;
import com.grindbandit.metrics.ranking.PrecisionRecallAtK;

/**
 * Unit tests for Wave 4 ranking metrics, probabilistic sketches, and post-hoc calibration.
 */
public final class Wave4SketchCalibTest {

    private Wave4SketchCalibTest() {}

    public static void runAll() {
        testRankingMetrics();
        testSketches();
        testPostHocCalibration();
        testBrierAndAdaptiveBins();
    }

    private static void testRankingMetrics() {
        double ideal = NdcgEvaluator.ndcg(new double[]{3, 2, 1, 0}, 4, true);
        TestAssert.assertNear(1.0, ideal, 1e-12, "Ideal ranking NDCG = 1");
        double worst = NdcgEvaluator.ndcg(new double[]{0, 1, 2, 3}, 4, true);
        TestAssert.assertTrue(worst < 0.7, "Reversed ranking lower NDCG");

        double mrr = MeanReciprocalRank.mrr(new boolean[][]{{true, false}, {false, true}});
        TestAssert.assertNear(0.75, mrr, 1e-12, "MRR = (1 + 0.5)/2");

        PrecisionRecallAtK.Metrics pr = PrecisionRecallAtK.evaluate(new boolean[]{true, false, true, false}, 4, 2);
        TestAssert.assertNear(0.5, pr.precision, 1e-12, "Precision@2 = 0.5");
        TestAssert.assertNear(0.25, pr.recall, 1e-12, "Recall@2 = 0.25");

        double err = ExpectedReciprocalRank.err(new double[]{4, 2, 0}, 4.0);
        TestAssert.assertTrue(err > 0.8 && err <= 1.0, "ERR high for top-graded item");
    }

    private static void testSketches() {
        HyperLogLog hll = new HyperLogLog(10);
        for (int i = 0; i < 500; i++) hll.add("user-" + i);
        long est = hll.estimate();
        TestAssert.assertTrue(est > 380 && est < 620, "HLL within reasonable error: " + est);

        CountMinSketch cms = new CountMinSketch(4, 256);
        cms.add("arm-a", 15);
        cms.add("arm-b", 3);
        TestAssert.assertTrue(cms.estimate("arm-a") >= 15, "CMS never underestimates");
        TestAssert.assertEquals(18L, cms.totalCount(), "CMS tracks total count");

        BloomFilter bf = new BloomFilter(200, 0.01);
        for (int i = 0; i < 100; i++) bf.add("imp-" + i);
        for (int i = 0; i < 100; i++) {
            TestAssert.assertTrue(bf.mightContain("imp-" + i), "Bloom zero false negatives");
        }

        TDigestSketch td = new TDigestSketch(32);
        for (int i = 1; i <= 1000; i++) td.add(i);
        double med = td.quantile(0.5);
        TestAssert.assertTrue(med > 450 && med < 550, "TDigest median near 500: " + med);
    }

    private static void testPostHocCalibration() {
        double[] logits = {-3, -2, -1, 1, 2, 3};
        double[] labels = {0, 0, 0, 1, 1, 1};
        TemperatureScaling ts = new TemperatureScaling();
        double t = ts.fit(logits, labels);
        TestAssert.assertTrue(t > 0.04 && t <= 20.0, "Temperature positive");
        TestAssert.assertTrue(ts.predict(3.0) > ts.predict(-3.0), "Monotonic calibrated probability");

        PlattScaling platt = new PlattScaling();
        platt.fit(logits, labels, 0.2, 200, 0.01);
        TestAssert.assertTrue(platt.predict(2.0) > 0.7, "Platt assigns high prob to positive logit");

        double[] probs = {0.1, 0.2, 0.3, 0.7, 0.8, 0.9};
        BetaCalibration beta = new BetaCalibration();
        beta.fit(probs, labels, 0.1, 200);
        TestAssert.assertTrue(beta.predict(0.9) > beta.predict(0.1), "Beta calibration monotonic");

        VectorScaling vs = new VectorScaling(2);
        double[][] mLogits = {{-2, 2}, {2, -2}, {-1, 1}, {1, -1}};
        int[] mLabels = {1, 0, 1, 0};
        vs.fit(mLogits, mLabels, 0.2, 100, 0.01);
        double[] out = vs.predict(new double[]{2, -2});
        TestAssert.assertTrue(out[0] > out[1], "Vector scaling favors true class");
    }

    private static void testBrierAndAdaptiveBins() {
        double[] probs = {0.1, 0.1, 0.2, 0.3, 0.8, 0.8, 0.9, 0.9};
        double[] labels = {0, 0, 0, 1, 1, 1, 1, 0};
        BrierDecomposition.Result dec = BrierDecomposition.decompose(probs, labels, 4);
        double reconstructed = dec.reliability - dec.resolution + dec.uncertainty;
        TestAssert.assertNear(dec.brier, reconstructed, 0.05, "Murphy identity holds approximately");

        AdaptiveReliabilityBins.Summary sum = AdaptiveReliabilityBins.compute(probs, labels, 2);
        TestAssert.assertEquals(2, sum.bins.length, "Two quantile bins created");
        TestAssert.assertEquals(4, sum.bins[0].count, "Equal-frequency bin count = 4");
    }
}
