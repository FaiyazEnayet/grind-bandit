package com.grindbandit;

import com.grindbandit.bandits.contextual.ContextualThompsonLinear;
import com.grindbandit.bandits.contextual.DisjointLinUcb;
import com.grindbandit.bandits.thompson.BetaThompsonBandit;
import com.grindbandit.bandits.thompson.GaussianThompsonBandit;
import com.grindbandit.bayesian.ConjugateBetaBinomial;
import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.LinearSolver;
import com.grindbandit.math.MatrixOps;
import com.grindbandit.math.VectorOps;

import java.util.Random;

/**
 * Invariant and property tests covering Bayesian posterior conservation,
 * Thompson sampling deterministic seed reproducibility, contextual ridge/UCB
 * geometry, regret contraction, and numerical stability under extreme inputs.
 */
public final class BanditInvariantPropertyTest {

    private BanditInvariantPropertyTest() {
    }

    public static void runAll() {
        testBetaBinomialConservationAndCommutativity();
        testBetaBinomialMonotonicShrinkageAndBounds();
        testBetaBinomialValidation();
        testBetaThompsonSeedReproducibilityAndConvergence();
        testGaussianThompsonPrecisionAdditivityAndOrderInvariance();
        testDisjointLinUcbRidgeEquivalenceAndBonusShrinkage();
        testDisjointLinUcbExplorationMonotonicityAndExtremeRewards();
        testContextualThompsonSeedReproducibilityAndWinProbability();
        testDisjointLinUcbRegretContraction();
    }

    private static void testBetaBinomialConservationAndCommutativity() {
        double[] priors = {0.5, 1.0, 2.5, 10.0};
        Random rng = new Random(1701L);

        for (double priorA : priors) {
            double priorB = priorA + 0.5;
            ConjugateBetaBinomial forward = new ConjugateBetaBinomial(priorA, priorB);
            int totalSuccess = 0;
            int totalFailure = 0;

            for (int step = 0; step < 25; step++) {
                int s = rng.nextInt(7) - 1; // includes -1 to verify negative clamping
                int f = rng.nextInt(7) - 1;
                forward.update(s, f);
                totalSuccess += Math.max(0, s);
                totalFailure += Math.max(0, f);

                TestAssert.assertNear(
                        priorA + priorB + totalSuccess + totalFailure,
                        forward.alpha() + forward.beta(),
                        1e-12,
                        "Beta-Binomial total pseudo-count conservation"
                );
                TestAssert.assertNear(
                        (priorA + totalSuccess) / (priorA + priorB + totalSuccess + totalFailure),
                        forward.mean(),
                        1e-12,
                        "Beta-Binomial closed-form posterior mean"
                );
            }

            // Order commutativity across distinct update batches.
            ConjugateBetaBinomial ab = new ConjugateBetaBinomial(priorA, priorB);
            ConjugateBetaBinomial ba = new ConjugateBetaBinomial(priorA, priorB);
            ab.update(4, 1);
            ab.update(1, 7);
            ba.update(1, 7);
            ba.update(4, 1);
            TestAssert.assertNear(ab.alpha(), ba.alpha(), 0.0, "Alpha update commutativity");
            TestAssert.assertNear(ab.beta(), ba.beta(), 0.0, "Beta update commutativity");
            TestAssert.assertNear(ab.mean(), ba.mean(), 0.0, "Mean update commutativity");
            TestAssert.assertNear(ab.variance(), ba.variance(), 0.0, "Variance update commutativity");
        }
    }

    private static void testBetaBinomialMonotonicShrinkageAndBounds() {
        ConjugateBetaBinomial posterior = new ConjugateBetaBinomial(1.0, 1.0);
        // Mode falls back to mean when alpha <= 1 or beta <= 1.
        TestAssert.assertNear(posterior.mean(), posterior.mode(), 1e-12, "Uniform prior mode fallback");

        double prevVar = posterior.variance();
        double prevUnclippedWidth = Double.POSITIVE_INFINITY;
        for (int i = 0; i < 40; i++) {
            posterior.update(i % 3 == 0 ? 0 : 1, i % 3 == 0 ? 1 : 0);
            double var = posterior.variance();
            double[] ci = posterior.normalApproxCredibleInterval(1.96);
            double curWidth = width(ci);

            TestAssert.assertTrue(var < prevVar, "Posterior variance strictly shrinks with data");
            TestAssert.assertInRange(ci[0], 0.0, posterior.mean(), "CI lower bound in [0, mean]");
            TestAssert.assertInRange(ci[1], posterior.mean(), 1.0, "CI upper bound in [mean, 1]");
            if (ci[0] > 0.0 && ci[1] < 1.0) {
                TestAssert.assertTrue(curWidth < prevUnclippedWidth,
                        "Unclipped credible interval width strictly shrinks");
                prevUnclippedWidth = curWidth;
            }
            if (posterior.alpha() > 1.0 && posterior.beta() > 1.0) {
                double expectedMode = (posterior.alpha() - 1.0) / (posterior.alpha() + posterior.beta() - 2.0);
                TestAssert.assertNear(expectedMode, posterior.mode(), 1e-12, "Interior Beta mode formula");
            }
            prevVar = var;
        }
    }

    private static void testBetaBinomialValidation() {
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> new ConjugateBetaBinomial(0.0, 1.0),
                "Reject zero prior alpha");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> new ConjugateBetaBinomial(1.0, -0.5),
                "Reject negative prior beta");
    }

    private static void testBetaThompsonSeedReproducibilityAndConvergence() {
        BetaThompsonBandit a = new BetaThompsonBandit(4, 1.0, 1.0, 20270102L);
        BetaThompsonBandit b = new BetaThompsonBandit(4, 1.0, 1.0, 20270102L);
        BetaThompsonBandit c = new BetaThompsonBandit(4, 1.0, 1.0, 99999991L);

        double[] trueProbs = {0.10, 0.25, 0.85, 0.35};
        Random env = new Random(555L);
        boolean anyDivergence = false;

        for (int t = 0; t < 160; t++) {
            int actionA = a.selectAction();
            int actionB = b.selectAction();
            int actionC = c.selectAction();
            TestAssert.assertEquals(actionA, actionB, "Same seed yields identical action at step " + t);
            if (actionA != actionC) {
                anyDivergence = true;
            }
            boolean reward = env.nextDouble() < trueProbs[actionA];
            a.update(actionA, reward);
            b.update(actionB, reward);
            c.update(actionC, env.nextDouble() < trueProbs[actionC]);
        }
        TestAssert.assertTrue(anyDivergence, "Different seeds produce distinct exploration paths");
        for (int arm = 0; arm < 4; arm++) {
            TestAssert.assertNear(a.posteriorMean(arm), b.posteriorMean(arm), 0.0,
                    "Identical posterior mean for arm " + arm);
            TestAssert.assertInRange(a.posteriorMean(arm), 0.0, 1.0, "Posterior mean bounded");
        }

        // Fractional prior stability under Marsaglia-Tsang Gamma sampling.
        BetaThompsonBandit sparse = new BetaThompsonBandit(3, 1e-4, 1e-4, 77L);
        sparse.update(2, true);
        sparse.update(2, true);
        sparse.update(0, false);
        for (int t = 0; t < 30; t++) {
            int arm = sparse.selectAction();
            TestAssert.assertTrue(arm >= 0 && arm < 3, "Sparse-prior Thompson returns valid arm");
            TestAssert.assertFinite(sparse.posteriorMean(arm), "Sparse-prior mean stays finite");
        }
    }

    private static void testGaussianThompsonPrecisionAdditivityAndOrderInvariance() {
        double priorMean = 0.25;
        double priorVar = 4.0;
        double obsVar = 0.5;
        double priorPrec = 1.0 / priorVar;
        double obsPrec = 1.0 / obsVar;

        GaussianThompsonBandit b1 = new GaussianThompsonBandit(3, priorMean, priorVar, obsVar, 101L);
        GaussianThompsonBandit b2 = new GaussianThompsonBandit(3, priorMean, priorVar, obsVar, 101L);

        double[] rewards = {1.5, -1e4, 1e4, 0.0, 2.75, -0.5, 4.0};
        double prevStd = b1.posteriorStd(1);
        double runningSum = 0.0;

        for (int i = 0; i < rewards.length; i++) {
            b1.update(1, rewards[i]);
            runningSum += rewards[i];

            double expectedPrec = priorPrec + (i + 1) * obsPrec;
            double expectedStd = 1.0 / Math.sqrt(expectedPrec);
            double expectedMean = (priorPrec * priorMean + obsPrec * runningSum) / expectedPrec;

            TestAssert.assertFinite(b1.posteriorMean(1), "Extreme reward mean finite");
            TestAssert.assertNear(expectedStd, b1.posteriorStd(1), 1e-12, "Exact precision additivity");
            TestAssert.assertNear(expectedMean, b1.posteriorMean(1), 1e-9, "Exact conjugate Gaussian mean");
            TestAssert.assertTrue(b1.posteriorStd(1) < prevStd, "Gaussian posterior std strictly shrinks");
            prevStd = b1.posteriorStd(1);
        }

        // Reverse order yields identical posterior moments.
        for (int i = rewards.length - 1; i >= 0; i--) {
            b2.update(1, rewards[i]);
        }
        TestAssert.assertNear(b1.posteriorMean(1), b2.posteriorMean(1), 1e-9, "Order-invariant mean");
        TestAssert.assertNear(b1.posteriorStd(1), b2.posteriorStd(1), 1e-12, "Order-invariant std");
    }

    private static void testDisjointLinUcbRidgeEquivalenceAndBonusShrinkage() {
        int d = 3;
        double lambda = 1.5;
        DisjointLinUcb bandit = new DisjointLinUcb(2, d, 0.8, lambda);

        double[][] contexts = {
                {1.0, 0.2, -0.5},
                {-0.4, 1.1, 0.3},
                {0.7, -0.8, 0.9},
                {0.1, 0.6, -1.2},
                {-0.9, -0.3, 0.5}
        };
        double[] rewards = {1.2, -0.4, 2.0, 0.7, -0.9};

        double[][] gram = MatrixOps.scaledIdentity(d, lambda);
        double[] rhs = new double[d];
        for (int i = 0; i < contexts.length; i++) {
            bandit.update(0, contexts[i], rewards[i]);
            MatrixOps.addOuterInPlace(gram, contexts[i], 1.0);
            VectorOps.axpyInPlace(rhs, rewards[i], contexts[i]);
        }

        double[] expectedTheta = LinearSolver.solveSpd(gram, rhs);
        TestAssert.assertArrayNear(expectedTheta, bandit.theta(0), 1e-11,
                "DisjointLinUcb theta matches normal equations");

        // Repeated observations along one direction strictly shrink bonus.
        double[] probe = {0.6, -0.2, 0.8};
        double[][] armCtx = {probe, probe};
        double prevBonus = bandit.score(armCtx).bonuses()[0];
        for (int t = 0; t < 15; t++) {
            bandit.update(0, probe, 0.5);
            double curBonus = bandit.score(armCtx).bonuses()[0];
            TestAssert.assertTrue(curBonus < prevBonus, "Exploration bonus strictly shrinks along repeated context");
            TestAssert.assertTrue(curBonus >= 0.0, "Exploration bonus non-negative");
            prevBonus = curBonus;
        }
    }

    private static void testDisjointLinUcbExplorationMonotonicityAndExtremeRewards() {
        double[] x0 = {1.0, 0.5};
        double[] x1 = {-0.3, 0.9};
        double[][] contexts = {x0, x1};

        DisjointLinUcb low = new DisjointLinUcb(2, 2, 0.2, 1.0);
        DisjointLinUcb high = new DisjointLinUcb(2, 2, 1.6, 1.0);
        double[][] obs = {x0, x1, {0.2, -0.4}};
        double[] ys = {1e5, -1e5, 0.0};
        for (int i = 0; i < obs.length; i++) {
            low.update(i % 2, obs[i], ys[i]);
            high.update(i % 2, obs[i], ys[i]);
        }

        DisjointLinUcb.Decision dLow = low.score(contexts);
        DisjointLinUcb.Decision dHigh = high.score(contexts);
        double probSum = 0.0;
        for (int a = 0; a < 2; a++) {
            TestAssert.assertFinite(dLow.ucbScores()[a], "Low-alpha UCB finite under extreme rewards");
            TestAssert.assertFinite(dHigh.ucbScores()[a], "High-alpha UCB finite under extreme rewards");
            TestAssert.assertNear(dLow.expectedRewards()[a], dHigh.expectedRewards()[a], 1e-10,
                    "Expected reward independent of exploration weight");
            TestAssert.assertNear(8.0 * dLow.bonuses()[a], dHigh.bonuses()[a], 1e-9,
                    "Bonus scales linearly with alpha");
            TestAssert.assertTrue(dHigh.ucbScores()[a] >= dLow.ucbScores()[a],
                    "UCB score monotone in alpha");
            probSum += dHigh.actionProbabilities()[a];
        }
        TestAssert.assertNear(1.0, probSum, 1e-12, "Action probabilities sum to 1");

        // Zero context yields zero bonus and finite score.
        DisjointLinUcb.Decision zeroDec = high.score(new double[][]{{0.0, 0.0}, {0.0, 0.0}});
        TestAssert.assertNear(0.0, zeroDec.bonuses()[0], 1e-12, "Zero context bonus is 0");
        TestAssert.assertNear(0.0, zeroDec.expectedRewards()[0], 1e-12, "Zero context mean is 0");

        // Validation guards against non-finite rewards and bad arm indices.
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> low.update(0, x0, Double.NaN),
                "Reject NaN reward");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> low.update(0, x0, Double.POSITIVE_INFINITY),
                "Reject infinite reward");
        TestAssert.assertThrows(IndexOutOfBoundsException.class,
                () -> low.update(2, x0, 1.0),
                "Reject out-of-bounds arm");
    }

    private static void testContextualThompsonSeedReproducibilityAndWinProbability() {
        ContextualThompsonLinear tsA = new ContextualThompsonLinear(3, 1.0, 0.5);
        ContextualThompsonLinear tsB = new ContextualThompsonLinear(3, 1.0, 0.5);
        ContextualThompsonLinear tsDouble = new ContextualThompsonLinear(3, 1.0, 1.0);

        double[][] candidates = {
                {1.0, 0.0, 0.2},
                {0.1, 1.0, -0.3},
                {-0.5, 0.2, 1.0}
        };

        double initialTrace = trace(tsA.posteriorCovariance());
        double[][] obs = {
                {1.0, 0.1, 0.0},
                {0.0, 1.0, 0.2},
                {0.2, 0.0, 1.0}
        };
        double[] ys = {2.0, -0.5, 0.4};
        for (int i = 0; i < obs.length; i++) {
            tsA.update(obs[i], ys[i]);
            tsB.update(obs[i], ys[i]);
            tsDouble.update(obs[i], ys[i]);
        }

        double[][] covA = tsA.posteriorCovariance();
        double[][] covDouble = tsDouble.posteriorCovariance();
        TestAssert.assertTrue(trace(covA) < initialTrace, "Posterior covariance trace contracts after updates");
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                TestAssert.assertNear(covA[r][c], covA[c][r], 1e-12, "Posterior covariance symmetry");
                TestAssert.assertNear(4.0 * covA[r][c], covDouble[r][c], 1e-11,
                        "Covariance scales quadratically with explorationScale");
            }
        }

        DeterministicRng rngA = new DeterministicRng(314159L);
        DeterministicRng rngB = new DeterministicRng(314159L);
        for (int t = 0; t < 20; t++) {
            double[] sampleA = tsA.sampleTheta(rngA);
            double[] sampleB = tsB.sampleTheta(rngB);
            TestAssert.assertArrayNear(sampleA, sampleB, 0.0, "Identical seeded theta sample");
            int armA = tsA.selectArm(candidates, rngA);
            int armB = tsB.selectArm(candidates, rngB);
            TestAssert.assertEquals(armA, armB, "Identical seeded arm choice");
        }

        // Pairwise win probability invariants.
        TestAssert.assertNear(0.5, tsA.pairwiseWinProbability(candidates[0], candidates[0]), 1e-12,
                "Self win probability is 0.5");
        double p01 = tsA.pairwiseWinProbability(candidates[0], candidates[1]);
        double p10 = tsA.pairwiseWinProbability(candidates[1], candidates[0]);
        TestAssert.assertNear(1.0, p01 + p10, 1e-12, "Pairwise win probability antisymmetry");
        TestAssert.assertInRange(p01, 0.0, 1.0, "Pairwise win probability bounded");

        tsA.update(candidates[0], 5.0);
        double p01After = tsA.pairwiseWinProbability(candidates[0], candidates[1]);
        TestAssert.assertTrue(p01After > p01, "Positive evidence increases pairwise win probability");

        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> tsA.update(new double[]{1.0, 2.0}, 1.0),
                "Reject mismatched feature dimension");
    }

    private static void testDisjointLinUcbRegretContraction() {
        int numArms = 3;
        int dim = 3;
        double[][] trueWeights = {
                {1.5, -0.5, 0.2},
                {-0.4, 1.6, 0.1},
                {0.2, 0.1, 1.4}
        };
        DisjointLinUcb bandit = new DisjointLinUcb(numArms, dim, 0.7, 1.0);
        Random rng = new Random(4242L);
        int horizon = 120;
        double firstHalfRegret = 0.0;
        double secondHalfRegret = 0.0;

        for (int t = 0; t < horizon; t++) {
            double[] x = {rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian()};
            double[][] armContexts = {x, x, x};
            double bestMean = Double.NEGATIVE_INFINITY;
            double[] means = new double[numArms];
            for (int a = 0; a < numArms; a++) {
                means[a] = VectorOps.dot(trueWeights[a], x);
                if (means[a] > bestMean) {
                    bestMean = means[a];
                }
            }
            int chosen = bandit.score(armContexts).chosenArm();
            double instRegret = bestMean - means[chosen];
            if (t < horizon / 2) {
                firstHalfRegret += instRegret;
            } else {
                secondHalfRegret += instRegret;
            }
            double observed = means[chosen] + 0.05 * rng.nextGaussian();
            bandit.update(chosen, x, observed);
        }

        TestAssert.assertTrue(secondHalfRegret < firstHalfRegret,
                "DisjointLinUcb cumulative regret contracts in second half: first="
                        + firstHalfRegret + " second=" + secondHalfRegret);
    }

    private static double width(double[] interval) {
        return interval[1] - interval[0];
    }

    private static double trace(double[][] m) {
        double sum = 0.0;
        for (int i = 0; i < m.length; i++) {
            sum += m[i][i];
        }
        return sum;
    }
}
