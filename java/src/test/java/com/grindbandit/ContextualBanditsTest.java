package com.grindbandit;

import com.grindbandit.bandits.contextual.ContextualBanditBenchmark;
import com.grindbandit.bandits.contextual.HybridLinUcb;
import com.grindbandit.bandits.contextual.KernelUcbBandit;
import com.grindbandit.bandits.contextual.OnlineCoverBandit;

import java.util.List;
import java.util.Random;

/**
 * Unit tests for contextual bandit algorithms and the synthetic benchmark harness.
 */
public final class ContextualBanditsTest {

    public static void runAll() {
        testHybridLinUcb();
        testOnlineCoverBandit();
        testKernelUcbBandit();
        testContextualBenchmark();
    }

    private static void testHybridLinUcb() {
        HybridLinUcb bandit = new HybridLinUcb(2, 2, 2, 0.5, 1.0);
        Random rng = new Random(42L);
        for (int t = 0; t < 60; t++) {
            double[] z = {rng.nextGaussian(), rng.nextGaussian()};
            double[][] shared = {z, z};
            double[][] armF = {{1.0, 0.0}, {0.0, 1.0}};
            int arm = bandit.selectArm(shared, armF);
            double reward = 2.0 * z[0] + (arm == 0 ? 1.0 : 0.0);
            bandit.update(arm, shared[arm], armF[arm], reward);
        }
        double[] sharedEst = bandit.getSharedEstimate();
        TestAssert.assertTrue(sharedEst[0] > 1.0, "HybridLinUCB learns positive shared weight");
    }

    private static void testOnlineCoverBandit() {
        OnlineCoverBandit bandit = new OnlineCoverBandit(3, 2, 5, 0.05, 0.05, 123L);
        double[] ctx = {1.0, -0.5};
        double[] probs = bandit.actionProbabilities(ctx);
        double sum = probs[0] + probs[1] + probs[2];
        TestAssert.assertNear(1.0, sum, 1e-12, "Probabilities sum to 1");
        int arm = bandit.selectArm(ctx);
        TestAssert.assertTrue(arm >= 0 && arm < 3, "Valid selected arm");
        bandit.update(ctx, arm, 1.0, probs[arm]);
    }

    private static void testKernelUcbBandit() {
        KernelUcbBandit bandit = new KernelUcbBandit(2, 1.0, 0.1, 1.0, 30);
        double[] ctx = {0.5, 0.5};
        for (int t = 0; t < 15; t++) {
            bandit.update(0, ctx, 0.9);
            bandit.update(1, ctx, 0.1);
        }
        TestAssert.assertEquals(0, bandit.selectArm(ctx), "KernelUCB prefers higher-reward arm");
    }

    private static void testContextualBenchmark() {
        ContextualBanditBenchmark.SyntheticLinearEnvironment env =
                new ContextualBanditBenchmark.SyntheticLinearEnvironment("lin-3", 3, 4, 0.05, false, 7L);
        ContextualBanditBenchmark.PolicyBuilder randomBuilder = (k, d, seed) ->
                new ContextualBanditBenchmark.ContextualPolicy() {
                    @Override public String name() { return "random"; }
                    @Override public int selectArm(double[] context, Random rng) { return rng.nextInt(k); }
                    @Override public void update(int arm, double[] context, double reward) {}
                };
        ContextualBanditBenchmark.BenchmarkResult res =
                ContextualBanditBenchmark.evaluate(env, randomBuilder, 100, 3, 19L);
        TestAssert.assertEquals("random", res.policyName, "Policy name preserved");
        TestAssert.assertEquals(100, res.regretCurve.length, "Regret curve length");
        String md = ContextualBanditBenchmark.formatMarkdownTable(List.of(res));
        TestAssert.assertTrue(md.contains("random"), "Markdown table includes policy");
    }
}
