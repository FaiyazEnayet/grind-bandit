package com.grindbandit;

import com.grindbandit.bayesian.BayesianModelAveraging;
import com.grindbandit.bayesian.ConjugateBetaBinomial;
import com.grindbandit.bayesian.ConjugateNormalInverseGamma;
import com.grindbandit.bayesian.GaussianProcess1D;
import com.grindbandit.ranking.BradleyTerryModel;
import com.grindbandit.ranking.EloRatingSystem;
import com.grindbandit.ranking.PlackettLuceModel;
import com.grindbandit.ranking.RankAggregation;

import java.util.List;

/**
 * Unit tests for com.grindbandit.ranking and com.grindbandit.bayesian packages.
 */
public final class RankingBayesianTest {

    public static void runAll() {
        testElo();
        testBradleyTerry();
        testPlackettLuceAndAggregation();
        testBetaBinomial();
        testNormalInverseGamma();
        testGaussianProcess1D();
        testBayesianModelAveraging();
    }

    private static void testElo() {
        EloRatingSystem elo = EloRatingSystem.standard();
        TestAssert.assertNear(0.5, elo.expectedScore(1500.0, 1500.0), 1e-12, "Equal Elo = 0.5");
        double[] next = elo.updatePair(1500.0, 1500.0, 1.0);
        TestAssert.assertNear(1516.0, next[0], 1e-12, "Winner gains K/2");
        TestAssert.assertNear(1484.0, next[1], 1e-12, "Loser drops K/2");
    }

    private static void testBradleyTerry() {
        double[][] wins = {
                {0.0, 9.0, 10.0},
                {1.0, 0.0, 6.0},
                {0.0, 4.0, 0.0}
        };
        BradleyTerryModel bt = new BradleyTerryModel(3);
        bt.fit(wins, 200, 1e-9);
        TestAssert.assertTrue(bt.winProbability(0, 1) > 0.7, "Dominant player has high win prob");
        TestAssert.assertTrue(bt.getSkills()[0] > bt.getSkills()[1], "Skill order 0 > 1");
    }

    private static void testPlackettLuceAndAggregation() {
        PlackettLuceModel pl = new PlackettLuceModel(new double[]{3.0, 1.0});
        TestAssert.assertNear(0.75, pl.probability(new int[]{0, 1}), 1e-12, "PL prob [0,1] = 0.75");
        double[] borda = RankAggregation.bordaScores(List.of(new int[]{0, 1, 2}, new int[]{0, 2, 1}), 3);
        TestAssert.assertNear(6.0, borda[0], 1e-12, "Borda winner score = 6");
        double[] rrf = RankAggregation.reciprocalRankFusion(List.of(new int[]{0, 1}, new int[]{1, 0}), 2, 60.0);
        TestAssert.assertNear(rrf[0], rrf[1], 1e-12, "Symmetric RRF tie");
    }

    private static void testBetaBinomial() {
        ConjugateBetaBinomial bb = new ConjugateBetaBinomial(1.0, 1.0);
        bb.update(8, 2);
        TestAssert.assertNear(9.0 / 12.0, bb.mean(), 1e-12, "Beta posterior mean");
        double[] ci = bb.normalApproxCredibleInterval(1.96);
        TestAssert.assertTrue(ci[0] < bb.mean() && ci[1] > bb.mean(), "CI brackets mean");
    }

    private static void testNormalInverseGamma() {
        ConjugateNormalInverseGamma nig = new ConjugateNormalInverseGamma(0.0, 1.0, 2.0, 1.0);
        for (int i = 0; i < 20; i++) nig.update(5.0);
        TestAssert.assertNear(5.0, nig.posteriorMean(), 0.3, "NIG posterior mean approaches 5");
    }

    private static void testGaussianProcess1D() {
        GaussianProcess1D gp = new GaussianProcess1D(1.0, 1.0, 1e-4);
        gp.fit(new double[]{0.0, 2.0}, new double[]{1.0, 3.0});
        double[] atKnot = gp.predict(0.0);
        TestAssert.assertNear(1.0, atKnot[0], 1e-2, "GP interpolates training point");
        TestAssert.assertTrue(atKnot[1] < 0.05, "Low variance near observation");
    }

    private static void testBayesianModelAveraging() {
        BayesianModelAveraging bma = new BayesianModelAveraging(new double[]{0.0, 0.0});
        TestAssert.assertNear(0.5, bma.getWeights()[0], 1e-12, "Equal evidence -> equal weights");
        TestAssert.assertNear(15.0, bma.predict(new double[]{10.0, 20.0}), 1e-12, "BMA weighted mean");
    }
}
