package com.grindbandit;

import com.grindbandit.bandits.AdversarialBandits;
import com.grindbandit.bandits.BanditRewardPriors;
import com.grindbandit.bandits.BestArmIdentification;
import com.grindbandit.bandits.NonStationaryBandits;
import com.grindbandit.math.DeterministicRng;

/**
 * Tests for conjugate posteriors, adversarial bandits, non-stationary bandits,
 * and best-arm identification algorithms.
 */
public final class BanditsTest {

    private BanditsTest() {
    }

    public static void runAll() {
        testPriors();
        testAdversarialBandits();
        testNonStationaryBandits();
        testBestArmIdentification();
    }

    private static void testPriors() {
        DeterministicRng rng = new DeterministicRng(11L);
        BanditRewardPriors.BetaBernoulliPosterior bb = new BanditRewardPriors.BetaBernoulliPosterior(1.0, 1.0);
        for (int i = 0; i < 8; i++) {
            bb.update(1.0);
        }
        for (int i = 0; i < 2; i++) {
            bb.update(0.0);
        }
        TestAssert.assertNear(9.0 / 12.0, bb.mean(), 1e-12, "beta posterior mean");
        TestAssert.assertInRange(bb.sample(rng), 0.0, 1.0, "beta sample in [0,1]");

        BanditRewardPriors.NormalGammaPosterior ng = new BanditRewardPriors.NormalGammaPosterior(0.0, 1.0, 2.0, 1.0);
        for (int i = 0; i < 20; i++) {
            ng.update(3.0);
        }
        TestAssert.assertTrue(ng.mean() > 2.5, "normal-gamma tracks 3.0");
        TestAssert.assertFinite(ng.sampleMean(rng), "ng sample finite");

        BanditRewardPriors.GammaPoissonPosterior gp = new BanditRewardPriors.GammaPoissonPosterior(1.0, 1.0);
        for (int i = 0; i < 10; i++) {
            gp.update(5.0);
        }
        TestAssert.assertNear(51.0 / 11.0, gp.mean(), 1e-12, "gamma-poisson mean");

        BanditRewardPriors.DirichletPosterior dir = new BanditRewardPriors.DirichletPosterior(new double[]{1, 1, 1});
        for (int i = 0; i < 10; i++) {
            dir.update(2);
        }
        double[] dm = dir.mean();
        TestAssert.assertTrue(dm[2] > dm[0] && dm[2] > dm[1], "dirichlet favors arm 2");
        double[] ds = dir.sample(rng);
        TestAssert.assertNear(1.0, ds[0] + ds[1] + ds[2], 1e-12, "dirichlet sample sums to 1");
    }

    private static void testAdversarialBandits() {
        DeterministicRng rng = new DeterministicRng(22L);
        double[] trueMeans = {0.2, 0.85, 0.35};
        AdversarialBandits.AdversarialPolicy[] policies = {
            new AdversarialBandits.Exp3(3, 0.15),
            new AdversarialBandits.Exp3P(3, 0.15, 0.05, 0.1),
            new AdversarialBandits.Exp3Ix(3, 0.2, 0.05)
        };
        for (AdversarialBandits.AdversarialPolicy pol : policies) {
            for (int t = 0; t < 250; t++) {
                int arm = pol.selectArm(rng);
                double r = rng.nextDouble() < trueMeans[arm] ? 1.0 : 0.0;
                pol.update(arm, r);
            }
            double[] p = pol.probabilities();
            double sum = p[0] + p[1] + p[2];
            TestAssert.assertNear(1.0, sum, 1e-10, pol.name() + " probs sum to 1");
            TestAssert.assertEquals(250L, pol.steps(), pol.name() + " steps");
        }
        AdversarialBandits.Hedge hedge = new AdversarialBandits.Hedge(3, 0.2);
        for (int t = 0; t < 50; t++) {
            hedge.updateAll(new double[]{0.1, 0.9, 0.2});
        }
        TestAssert.assertTrue(hedge.probabilities()[1] > 0.9, "hedge concentrates on best arm");
    }

    private static void testNonStationaryBandits() {
        NonStationaryBandits.DiscountedUcb ducb = new NonStationaryBandits.DiscountedUcb(2, 0.9, 1.0);
        for (int t = 0; t < 30; t++) {
            ducb.update(0, 1.0);
            ducb.update(1, 0.0);
        }
        for (int t = 0; t < 30; t++) {
            ducb.update(0, 0.0);
            ducb.update(1, 1.0);
        }
        TestAssert.assertTrue(ducb.estimatedMeans()[1] > ducb.estimatedMeans()[0], "ducb adapts to shift");

        NonStationaryBandits.SlidingWindowUcb sw = new NonStationaryBandits.SlidingWindowUcb(2, 20, 1.0);
        for (int t = 0; t < 40; t++) {
            sw.update(t % 2, t % 2 == 1 ? 1.0 : 0.0);
        }
        TestAssert.assertEquals(20, sw.windowFill(), "sw capped at windowSize");

        NonStationaryBandits.CusumResetUcb cu = new NonStationaryBandits.CusumResetUcb(2, 0.05, 1.5, 1.0);
        for (int t = 0; t < 20; t++) {
            cu.update(0, 0.0);
        }
        for (int t = 0; t < 20; t++) {
            cu.update(0, 1.0);
        }
        TestAssert.assertTrue(cu.resetCount(0) >= 1, "cusum detects shift and resets");
    }

    private static void testBestArmIdentification() {
        double[] means = {0.2, 0.3, 0.85, 0.25};
        java.util.function.BiFunction<Integer, DeterministicRng, Double> oracle =
                (arm, rng) -> rng.nextDouble() < means[arm] ? 1.0 : 0.0;
        BestArmIdentification.IdentificationResult se =
                BestArmIdentification.successiveElimination(4, 0.05, 80, oracle, 42L);
        TestAssert.assertEquals(2, se.bestArm(), "SE finds best arm 2");
        BestArmIdentification.IdentificationResult sh =
                BestArmIdentification.successiveHalving(4, 240, oracle, 42L);
        TestAssert.assertEquals(2, sh.bestArm(), "SH finds best arm 2");
        BestArmIdentification.IdentificationResult tt =
                BestArmIdentification.topTwoThompsonSampling(4, 240, 0.5, oracle, 42L);
        TestAssert.assertEquals(2, tt.bestArm(), "TTTS finds best arm 2");
    }
}
