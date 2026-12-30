package com.grindbandit;

import com.grindbandit.algebra.Polynomial;
import com.grindbandit.algebra.RunningPolynomialFit;
import com.grindbandit.cli.commands.AuditCommand;
import com.grindbandit.cli.commands.DiagnosticsCommand;
import com.grindbandit.curriculum.AdaptiveHintScheduler;
import com.grindbandit.curriculum.DifficultyLadderController;
import com.grindbandit.curriculum.MasteryVelocityTracker;
import com.grindbandit.curriculum.SessionGoalTracker;
import com.grindbandit.curriculum.SkillDecayForecaster;
import com.grindbandit.curriculum.TopicFatigueModel;
import com.grindbandit.ope.advanced.ActionOverlapMatrix;
import com.grindbandit.ope.advanced.OffPolicyConfidenceSeq;
import com.grindbandit.ope.advanced.OptimalClipSelector;
import com.grindbandit.ope.advanced.PropensityCalibrationAudit;
import com.grindbandit.ope.advanced.SelfNormalizedDrEstimator;
import com.grindbandit.ope.advanced.SwitchDrEstimator;
import com.grindbandit.replay.EpisodeTrajectory;
import com.grindbandit.replay.LogAnonymizer;
import com.grindbandit.replay.PrioritizedReplayBuffer;
import com.grindbandit.replay.StratifiedReplaySampler;

import java.util.List;
import java.util.Random;

/**
 * Unit tests for curriculum, advanced OPE, replay, algebra, and CLI command helpers.
 */
public final class Wave2Test {

    public static void runAll() {
        testCurriculum();
        testOpeAdvanced();
        testReplay();
        testAlgebraAndCommands();
    }

    private static void testCurriculum() {
        MasteryVelocityTracker vt = new MasteryVelocityTracker(4);
        vt.record(0L, 0.2);
        vt.record(86400L, 0.4);
        vt.record(172800L, 0.6);
        TestAssert.assertNear(0.2, vt.velocityPerDay(), 1e-9, "Velocity = 0.2/day");
        TestAssert.assertNear(1.0, vt.estimatedDaysToTarget(0.8), 1e-9, "1 day to 0.8");

        TopicFatigueModel fm = TopicFatigueModel.defaults();
        fm.recordPractice("dp");
        TestAssert.assertTrue(fm.fatigue("dp") > 0.0, "Fatigue increases after practice");
        TestAssert.assertTrue(fm.scorePenalty("dp") < 1.0, "Penalty applied");
        fm.resetSession();
        TestAssert.assertNear(0.0, fm.fatigue("dp"), 1e-12, "Session reset clears fatigue");

        DifficultyLadderController ladder = new DifficultyLadderController(1, 5, 2, 0.8, 0.4, 2);
        ladder.recordOutcome(true);
        int next = ladder.recordOutcome(true);
        TestAssert.assertEquals(3, next, "Promotes on 100% accuracy");

        AdaptiveHintScheduler hs = AdaptiveHintScheduler.defaults();
        TestAssert.assertEquals(AdaptiveHintScheduler.HintAction.STEP_BY_STEP,
                hs.decide(30, 30, 3, 0.5), "Full hint after 3 misses");
        TestAssert.assertEquals(AdaptiveHintScheduler.HintAction.NONE,
                hs.decide(10, 30, 0, 0.8), "No hint early");

        SessionGoalTracker goal = new SessionGoalTracker(5, 20.0, 0.2);
        goal.recordItem(4.0, 0.05);
        TestAssert.assertFalse(goal.isGoalMet(), "Goal not met yet");
        for (int i = 0; i < 4; i++) goal.recordItem(4.0, 0.05);
        TestAssert.assertTrue(goal.isGoalMet(), "Goal met after 5 items");

        double proj = SkillDecayForecaster.projectMastery(0.8, 10.0, 10.0);
        TestAssert.assertNear(0.4, proj, 1e-12, "Half-life halves mastery");
        TestAssert.assertNear(10.0, SkillDecayForecaster.daysUntilBelowThreshold(0.8, 10.0, 0.4), 1e-9, "Days to 0.4");
    }

    private static void testOpeAdvanced() {
        double[] rew = {1.0, 0.0, 1.0, 0.5};
        double[] tp = {0.5, 0.5, 0.8, 0.2};
        double[] lp = {0.5, 0.5, 0.4, 0.1};
        double[] predL = {0.6, 0.4, 0.6, 0.4};
        double[] predV = {0.55, 0.45, 0.65, 0.45};

        SwitchDrEstimator.SwitchDrResult sdr = SwitchDrEstimator.estimate(rew, tp, lp, predL, predV, 1.5);
        TestAssert.assertFinite(sdr.estimate, "Switch-DR finite");
        TestAssert.assertInRange(sdr.switchedFraction, 0.0, 1.0, "Switched fraction bounded");

        SelfNormalizedDrEstimator.SndrResult sndr =
                SelfNormalizedDrEstimator.estimate(rew, tp, lp, predL, predV, 5.0);
        TestAssert.assertFinite(sndr.estimate, "SNDR finite");
        TestAssert.assertTrue(sndr.kishEss > 0.0, "Positive Kish ESS");

        OptimalClipSelector.ClipCandidate clip =
                OptimalClipSelector.selectBest(rew, tp, lp, new double[]{1.0, 2.0, 5.0});
        TestAssert.assertTrue(clip.clipCap >= 1.0, "Valid selected clip cap");

        ActionOverlapMatrix.OverlapSummary ov = ActionOverlapMatrix.analyze(
                new double[][]{{0.5, 0.5}, {0.8, 0.2}},
                new double[][]{{0.6, 0.4}, {0.7, 0.3}},
                0.05);
        TestAssert.assertEquals(0, ov.unsupportedCount, "Full support");

        OffPolicyConfidenceSeq cs = new OffPolicyConfidenceSeq(1.0, 0.05);
        for (int i = 0; i < 20; i++) cs.update(0.7);
        TestAssert.assertTrue(cs.currentInterval().lower <= 0.7 && cs.currentInterval().upper >= 0.7,
                "CS covers mean");

        PropensityCalibrationAudit.ArmAudit[] audit = PropensityCalibrationAudit.audit(
                new int[]{0, 1, 0, 1},
                new double[][]{{0.5, 0.5}, {0.5, 0.5}, {0.5, 0.5}, {0.5, 0.5}});
        TestAssert.assertNear(0.0, audit[0].absoluteGap, 1e-12, "Exact calibration gap = 0");
    }

    private static void testReplay() {
        PrioritizedReplayBuffer<String> buf = new PrioritizedReplayBuffer<>(10, 0.6, 0.01);
        buf.add("a", 1.0);
        buf.add("b", 5.0);
        buf.add("c", 2.0);
        PrioritizedReplayBuffer.SampleBatch<String> batch = buf.sample(2, 0.4, new Random(42L));
        TestAssert.assertEquals(2, batch.items.size(), "Batch size 2");

        EpisodeTrajectory ep = new EpisodeTrajectory("ep-1");
        ep.addStep(0, 1.0, 0.5, new double[]{0.1, 0.2});
        ep.addStep(1, 2.0, 0.4, new double[]{0.3, 0.4});
        TestAssert.assertNear(3.0, ep.totalReward(), 1e-12, "Total reward");
        TestAssert.assertNear(2.0, ep.discountedReturn(0.5), 1e-12, "Discounted return");
        TestAssert.assertNear(0.4, ep.minPropensity(), 1e-12, "Min propensity");

        LogAnonymizer anon = new LogAnonymizer("salt-1");
        TestAssert.assertEquals(anon.pseudonymize("u1"), anon.pseudonymize("u1"), "Deterministic pseudonym");
        TestAssert.assertTrue(!anon.pseudonymize("u1").equals("u1"), "Raw ID obscured");

        List<String> sub = StratifiedReplaySampler.sample(
                List.of("a1", "a2", "b1", "b2"), new int[]{0, 0, 1, 1}, 0.5, 7L);
        TestAssert.assertEquals(2, sub.size(), "Stratified sample size 2");
    }

    private static void testAlgebraAndCommands() {
        Polynomial p = new Polynomial(1.0, 2.0, 3.0); // 1 + 2x + 3x^2
        TestAssert.assertNear(17.0, p.evaluate(2.0), 1e-12, "Polynomial evaluation");
        TestAssert.assertNear(14.0, p.derivative().evaluate(2.0), 1e-12, "Derivative at 2");
        Polynomial fit = RunningPolynomialFit.fit(new double[]{0, 1, 2, 3}, new double[]{1, 3, 5, 7}, 1, 1e-9);
        TestAssert.assertNear(1.0, RunningPolynomialFit.rSquared(fit, new double[]{0, 1, 2, 3}, new double[]{1, 3, 5, 7}), 1e-6, "Exact linear R^2");

        String auditMd = AuditCommand.execute("linucb", 1000, 500, 10, 0.02, 0.02, 0.16, 0.05, 0.01);
        TestAssert.assertTrue(auditMd.contains("PASS"), "Audit command passes healthy policy");
        String diagMd = DiagnosticsCommand.renderSummary("ucb1", 0.5, 0.51, 0.52, 0.03, 0.18, 0.7);
        TestAssert.assertTrue(diagMd.contains("SNIPS"), "Diagnostics markdown contains SNIPS");
    }
}
