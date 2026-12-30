package com.grindbandit;

import com.grindbandit.bandits.slate.CascadeClickModel;
import com.grindbandit.bandits.slate.PositionBasedClickModel;
import com.grindbandit.bandits.slate.SlateEvaluator;
import com.grindbandit.bandits.slate.SlateGreedyRanker;
import com.grindbandit.bandits.slate.SlateThompsonSampling;

import java.util.Random;

/**
 * Unit tests for slate bandit click models, rankers, Thompson sampling, and OPE.
 */
public final class SlateBanditsTest {

    public static void runAll() {
        testPositionBasedClickModel();
        testCascadeClickModel();
        testSlateThompsonSampling();
        testSlateGreedyRanker();
        testSlateEvaluator();
    }

    private static void testPositionBasedClickModel() {
        double[] exam = PositionBasedClickModel.powerLawExaminations(3, 1.0);
        double[] attr = {0.2, 0.8, 0.5, 0.9};
        PositionBasedClickModel pbm = new PositionBasedClickModel(exam, attr);
        TestAssert.assertEquals(3, pbm.slateSize(), "Slate size");
        TestAssert.assertEquals(4, pbm.catalogSize(), "Catalog size");
        TestAssert.assertNear(0.9, pbm.clickProbability(3, 0), 1e-12, "Top item at slot 0");
        TestAssert.assertTrue(pbm.optimalExpectedClicks() >= pbm.expectedClicks(new int[]{0, 1, 2}),
                "Optimal beats suboptimal");
        int[] clicks = pbm.sampleClicks(new int[]{3, 1, 2}, new Random(42L));
        TestAssert.assertEquals(3, clicks.length, "Clicks vector length");
    }

    private static void testCascadeClickModel() {
        double[] attr = {0.1, 0.7, 0.4};
        CascadeClickModel ccm = new CascadeClickModel(attr, 0.9);
        double opt = ccm.optimalExpectedReward(2);
        double sub = ccm.expectedReward(new int[]{0, 2});
        TestAssert.assertTrue(opt > sub, "Optimal cascade ordering beats suboptimal");
        int[] vec = ccm.sampleClickVector(new int[]{1, 2}, new Random(7L));
        int sum = vec[0] + vec[1];
        TestAssert.assertTrue(sum == 0 || sum == 1, "At most one click in cascade model");
    }

    private static void testSlateThompsonSampling() {
        SlateThompsonSampling ts = new SlateThompsonSampling(5, 2, 1.0, 1.0, 99L);
        double[] exam = {1.0, 0.6};
        for (int t = 0; t < 200; t++) {
            int[] slate = ts.selectSlate();
            TestAssert.assertEquals(2, slate.length, "Selected slate size");
            TestAssert.assertTrue(slate[0] != slate[1], "Distinct items in slate");
            int[] clicks = new int[2];
            for (int i = 0; i < 2; i++) {
                clicks[i] = slate[i] == 4 ? 1 : 0;
            }
            ts.updatePbm(slate, clicks, exam);
        }
        double[] means = ts.posteriorMeans();
        TestAssert.assertTrue(means[4] > means[0], "Best item has highest posterior mean");
    }

    private static void testSlateGreedyRanker() {
        double[] rel = {0.9, 0.85, 0.6};
        double[][] sim = {
                {1.0, 0.95, 0.1},
                {0.95, 1.0, 0.1},
                {0.1, 0.1, 1.0}
        };
        int[] topK = SlateGreedyRanker.rankTopK(rel, 2);
        TestAssert.assertEquals(0, topK[0], "Top item 0");
        TestAssert.assertEquals(1, topK[1], "Second item 1");
        int[] mmr = SlateGreedyRanker.rankMmr(rel, sim, 2, 0.5);
        TestAssert.assertEquals(0, mmr[0], "MMR first item 0");
        TestAssert.assertEquals(2, mmr[1], "MMR promotes diverse item 2");
        TestAssert.assertTrue(SlateGreedyRanker.slateDiversity(mmr, sim)
                > SlateGreedyRanker.slateDiversity(topK, sim), "MMR improves diversity");
    }

    private static void testSlateEvaluator() {
        double[] rels = {3.0, 2.0, 1.0, 0.0};
        TestAssert.assertNear(1.0, SlateEvaluator.ndcgAtK(rels, new int[]{0, 1, 2}, 3), 1e-12, "Ideal NDCG = 1");
        TestAssert.assertTrue(SlateEvaluator.ndcgAtK(rels, new int[]{3, 2, 1}, 3) < 0.5, "Poor ranking low NDCG");
        TestAssert.assertNear(0.5,
                SlateEvaluator.reciprocalRank(new int[]{0, 1, 2}, new boolean[]{false, true, false}), 1e-12, "MRR at pos 2");
        double ips = SlateEvaluator.clippedSlateIps(
                new double[]{0.5, 0.5}, new double[]{0.5, 0.5}, new double[]{1.0, 0.0}, 10.0);
        TestAssert.assertNear(0.5, ips, 1e-12, "On-policy slate IPS equals mean reward");
    }
}
