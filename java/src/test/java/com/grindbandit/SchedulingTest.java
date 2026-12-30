package com.grindbandit;

import com.grindbandit.scheduling.FsrsParameters;
import com.grindbandit.scheduling.LeitnerBoxScheduler;
import com.grindbandit.scheduling.ReviewQueuePlanner;
import com.grindbandit.scheduling.Sm2Scheduler;

import java.util.List;

/**
 * Unit tests for spaced repetition schedulers and review queue planning.
 */
public final class SchedulingTest {

    public static void runAll() {
        testSm2Scheduler();
        testLeitnerBoxScheduler();
        testReviewQueuePlanner();
        testFsrsParameters();
    }

    private static void testSm2Scheduler() {
        Sm2Scheduler.CardState s = Sm2Scheduler.CardState.initial();
        s = Sm2Scheduler.review(s, 5);
        TestAssert.assertEquals(1, s.repetitions, "First pass rep=1");
        TestAssert.assertEquals(1, s.intervalDays, "First pass interval=1");
        s = Sm2Scheduler.review(s, 4);
        TestAssert.assertEquals(2, s.repetitions, "Second pass rep=2");
        TestAssert.assertEquals(6, s.intervalDays, "Second pass interval=6");
        s = Sm2Scheduler.review(s, 5);
        TestAssert.assertTrue(s.intervalDays > 6, "Third pass grows interval");
        s = Sm2Scheduler.review(s, 1);
        TestAssert.assertEquals(0, s.repetitions, "Lapse resets reps");
        TestAssert.assertEquals(1, s.lapses, "Lapse count incremented");
        TestAssert.assertTrue(s.easeFactor >= Sm2Scheduler.MIN_EASE_FACTOR, "Ease factor floor respected");
        TestAssert.assertInRange(Sm2Scheduler.estimatedRecallProbability(s, 0.5), 0.0, 1.0, "Valid recall prob");
    }

    private static void testLeitnerBoxScheduler() {
        LeitnerBoxScheduler sched = LeitnerBoxScheduler.standardFiveBox();
        TestAssert.assertEquals(5, sched.numBoxes(), "Five boxes");
        TestAssert.assertEquals(1, sched.nextBox(0, true), "Promote box 0 -> 1");
        TestAssert.assertEquals(4, sched.nextBox(4, true), "Top box capped");
        TestAssert.assertEquals(0, sched.nextBox(3, false), "Miss demotes to box 0");
        TestAssert.assertEquals(16, sched.nextIntervalDays(4), "Top box interval 16 days");
        TestAssert.assertNear(0.5, sched.masteryRatio(new int[]{0, 4}), 1e-12, "Average mastery ratio");
    }

    private static void testReviewQueuePlanner() {
        List<ReviewQueuePlanner.ReviewCandidate> items = List.of(
                new ReviewQueuePlanner.ReviewCandidate("low", 0.9, 1.0, 30.0, false),
                new ReviewQueuePlanner.ReviewCandidate("urgent", 0.2, 2.0, 20.0, true),
                new ReviewQueuePlanner.ReviewCandidate("medium", 0.5, 1.0, 25.0, false));
        List<ReviewQueuePlanner.ReviewCandidate> plan = ReviewQueuePlanner.planSession(items, 50.0, 3);
        TestAssert.assertEquals("urgent", plan.get(0).itemId, "Most urgent item scheduled first");
        TestAssert.assertTrue(ReviewQueuePlanner.totalEstimatedSeconds(plan) <= 50.0, "Respects time budget");
    }

    private static void testFsrsParameters() {
        FsrsParameters fsrs = FsrsParameters.defaults();
        TestAssert.assertNear(1.0, fsrs.retrievability(0.0, 10.0), 1e-12, "Instantaneous retrievability = 1");
        TestAssert.assertTrue(fsrs.retrievability(10.0, 10.0) < 1.0, "Decays with elapsed time");
        double interval = fsrs.nextIntervalDays(5.0, 0.9);
        TestAssert.assertTrue(interval >= 1.0, "Positive review interval");
        double sInit = fsrs.updateStability(0.0, 3, 1.0);
        double sNext = fsrs.updateStability(sInit, 4, 0.85);
        TestAssert.assertTrue(sNext > sInit, "Easy review grows stability");
    }
}
