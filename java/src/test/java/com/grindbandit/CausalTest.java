package com.grindbandit;

import com.grindbandit.causal.CausalGraph;
import com.grindbandit.causal.DoubleMachineLearning;
import com.grindbandit.causal.EntropyBalancing;
import com.grindbandit.causal.EventStudyDid;
import com.grindbandit.causal.HeterogeneousEffects;
import com.grindbandit.causal.InstrumentalVariables;
import com.grindbandit.causal.MatchingEstimator;
import com.grindbandit.causal.PropensityBalance;
import com.grindbandit.causal.SensitivityBounds;
import com.grindbandit.causal.SyntheticControlEstimator;

import java.util.List;
import java.util.Set;

/**
 * Unit tests for causal inference estimators, DAG d-separation, sensitivity
 * bounds, entropy balancing, event study DiD, and synthetic control.
 */
public final class CausalTest {

    public static void runAll() {
        testCausalGraph();
        testSensitivityBounds();
        testEntropyBalancing();
        testEventStudyDid();
        testSyntheticControl();
        testPropensityBalanceAndMatching();
        testDmlAndIv();
        testHeterogeneousEffects();
    }

    private static void testCausalGraph() {
        CausalGraph g = new CausalGraph()
                .addEdge("Z", "T")
                .addEdge("Z", "Y")
                .addEdge("T", "M")
                .addEdge("M", "Y");
        TestAssert.assertTrue(g.isAcyclic(), "DAG should be acyclic");
        List<String> topo = g.topologicalSort();
        TestAssert.assertEquals(4, topo.size(), "Topo sort should include 4 nodes");
        TestAssert.assertTrue(topo.indexOf("Z") < topo.indexOf("T"), "Z before T");
        TestAssert.assertTrue(topo.indexOf("T") < topo.indexOf("M"), "T before M");
        TestAssert.assertTrue(topo.indexOf("M") < topo.indexOf("Y"), "M before Y");
        TestAssert.assertTrue(g.ancestors("Y").contains("Z"), "Z is ancestor of Y");
        TestAssert.assertTrue(g.descendants("Z").contains("Y"), "Y is descendant of Z");
        TestAssert.assertTrue(g.isDSeparated("T", "Y", Set.of("Z", "M")),
                "T and Y d-separated given Z and M");
        TestAssert.assertFalse(g.isDSeparated("T", "Y", Set.of()),
                "T and Y not d-separated with empty conditioning set");

        CausalGraph cyclic = new CausalGraph()
                .addEdge("A", "B")
                .addEdge("B", "C")
                .addEdge("C", "A");
        TestAssert.assertFalse(cyclic.isAcyclic(), "Cycle should be detected");
    }

    private static void testSensitivityBounds() {
        double[] outcomes = {0.8, 0.9, 0.7, 0.2, 0.3, 0.1};
        int[] treatment = {1, 1, 1, 0, 0, 0};
        SensitivityBounds.BoundResult manski = SensitivityBounds.manskiBounds(outcomes, treatment, 0.0, 1.0);
        TestAssert.assertTrue(manski.lowerBound <= manski.upperBound, "Manski lower <= upper");
        TestAssert.assertTrue(manski.lowerBound >= -1.0 && manski.upperBound <= 1.0, "Manski in [-1, 1]");

        double[] props = {0.4, 0.6, 0.5, 0.5, 0.4, 0.6};
        SensitivityBounds.BoundResult tan = SensitivityBounds.tanMarginalSensitivity(outcomes, props, treatment, 2.0);
        TestAssert.assertTrue(tan.lowerBound <= tan.upperBound, "Tan lower <= upper");

        double eVal = SensitivityBounds.eValue(2.0);
        TestAssert.assertNear(2.0 + Math.sqrt(2.0), eVal, 1e-12, "E-value formula");
        TestAssert.assertNear(1.0, SensitivityBounds.eValue(1.0), 1e-12, "E-value at null");
    }

    private static void testEntropyBalancing() {
        double[][] controls = {
                {0.0, 1.0},
                {1.0, 0.0},
                {2.0, 1.0},
                {3.0, 2.0},
                {1.0, 2.0}
        };
        double[] target = {1.5, 1.2};
        EntropyBalancing.BalanceResult res = EntropyBalancing.fit(controls, target, 100, 1e-8);
        TestAssert.assertTrue(res.converged, "Entropy balancing should converge");
        double wSum = 0.0;
        double m0 = 0.0;
        double m1 = 0.0;
        for (int i = 0; i < controls.length; i++) {
            wSum += res.weights[i];
            m0 += res.weights[i] * controls[i][0];
            m1 += res.weights[i] * controls[i][1];
        }
        TestAssert.assertNear(1.0, wSum, 1e-9, "Weights sum to 1");
        TestAssert.assertNear(target[0], m0, 1e-6, "First moment matched");
        TestAssert.assertNear(target[1], m1, 1e-6, "Second moment matched");
    }

    private static void testEventStudyDid() {
        int[] eventTime = {-2, -2, -1, -1, 0, 0, 1, 1};
        int[] treated = {1, 0, 1, 0, 1, 0, 1, 0};
        double[] outcome = {12.0, 2.0, 13.0, 3.0, 18.0, 4.0, 20.0, 5.0};
        EventStudyDid.EventStudyResult res = EventStudyDid.estimate(eventTime, treated, outcome, -1);
        TestAssert.assertNear(0.0, res.effectsByEventTime.get(-1), 1e-12, "Ref period effect is 0");
        TestAssert.assertNear(0.0, res.effectsByEventTime.get(-2), 1e-12, "Parallel pre-trend");
        TestAssert.assertNear(4.0, res.effectsByEventTime.get(0), 1e-12, "Post effect at t=0");
        TestAssert.assertNear(5.0, res.effectsByEventTime.get(1), 1e-12, "Post effect at t=1");
        TestAssert.assertNear(0.0, res.preTrendMaxAbsEffect, 1e-12, "Zero pre-trend deviation");
    }

    private static void testSyntheticControl() {
        double[][] donors = {
                {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
                {3.0, 4.0, 5.0, 6.0, 7.0, 8.0}
        };
        double[] treated = {2.0, 3.0, 4.0, 5.0, 9.0, 10.0};
        SyntheticControlEstimator.SyntheticControlResult res =
                SyntheticControlEstimator.fit(treated, donors, 4, 200, 0.5);
        TestAssert.assertNear(0.5, res.donorWeights[0], 0.05, "Donor 0 weight near 0.5");
        TestAssert.assertNear(0.5, res.donorWeights[1], 0.05, "Donor 1 weight near 0.5");
        TestAssert.assertTrue(res.postMeanEffect > 2.5, "Positive post-treatment effect detected");

        double[] proj = SyntheticControlEstimator.projectOntoSimplex(new double[]{1.2, -0.3, 0.5});
        double sum = proj[0] + proj[1] + proj[2];
        TestAssert.assertNear(1.0, sum, 1e-12, "Simplex projection sums to 1");
        TestAssert.assertTrue(proj[0] >= 0.0 && proj[1] >= 0.0 && proj[2] >= 0.0, "Non-negative weights");
    }

    private static void testPropensityBalanceAndMatching() {
        double[][] x = {{1.0}, {2.0}, {3.0}, {1.1}, {2.1}, {2.9}};
        double[] t = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0};
        double[] w = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
        List<PropensityBalance.FeatureBalance> bal = PropensityBalance.evaluate(x, t, w, List.of("f0"), 0.1);
        TestAssert.assertTrue(PropensityBalance.maxAbsWeightedSmd(bal) < 0.2, "Small weighted SMD");

        MatchingEstimator.MatchResult mr = MatchingEstimator.estimateAtt(
                new double[][]{{1.0}, {2.0}},
                new double[]{1.0, 0.0},
                new double[]{5.0, 2.0},
                1);
        TestAssert.assertNear(3.0, mr.att(), 1e-9, "Matching ATT recovers exact difference");
    }

    private static void testDmlAndIv() {
        int n = 40;
        double[][] X = new double[n][1];
        double[] T = new double[n];
        double[] Y = new double[n];
        double[] Z = new double[n];
        for (int i = 0; i < n; i++) {
            double x = ((i / 2) - 10.0) / 10.0;
            X[i][0] = x;
            Z[i] = i % 2;
            T[i] = i % 2;
            Y[i] = 1.0 + 0.5 * x + 2.0 * T[i];
        }
        DoubleMachineLearning.DmlResult dml = DoubleMachineLearning.estimatePlr(X, T, Y, 2, 1.0);
        TestAssert.assertFinite(dml.theta(), "DML theta is finite");

        InstrumentalVariables.IvResult iv = InstrumentalVariables.twoStageLeastSquares(Z, T, Y);
        TestAssert.assertNear(2.0, iv.localAte(), 1e-9, "2SLS IV recovers exact effect");
    }

    private static void testHeterogeneousEffects() {
        double[][] X = {{0.0}, {1.0}, {0.0}, {1.0}};
        double[] T = {1.0, 1.0, 0.0, 0.0};
        double[] Y = {3.0, 6.0, 1.0, 2.0};
        HeterogeneousEffects.TLearner learner = new HeterogeneousEffects.TLearner(0.01).fit(X, T, Y);
        double[] cate = learner.predictCate(X);
        TestAssert.assertEquals(4, cate.length, "CATE length matches observations");
        TestAssert.assertTrue(cate[1] > cate[0], "Higher CATE at x=1 than x=0");
    }
}
