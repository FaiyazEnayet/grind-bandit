package com.grindbandit;

import com.grindbandit.policy.guards.ActionFrequencyCapper;
import com.grindbandit.policy.guards.ExplorationBudgetTracker;
import com.grindbandit.policy.guards.FallbackPolicyRouter;
import com.grindbandit.policy.guards.SafetyConstraintGuard;
import com.grindbandit.policy.guards.ShadowModeComparator;

/**
 * Unit tests for com.grindbandit.policy.guards safety components.
 */
public final class PolicyGuardsTest {

    public static void runAll() {
        testSafetyConstraintGuard();
        testExplorationBudgetTracker();
        testActionFrequencyCapper();
        testFallbackPolicyRouter();
        testShadowModeComparator();
    }

    private static void testSafetyConstraintGuard() {
        SafetyConstraintGuard guard = new SafetyConstraintGuard(0.05, 0.80, 1e-6);
        TestAssert.assertTrue(guard.isValid(new double[]{0.5, 0.3, 0.2}), "Valid distribution");
        TestAssert.assertFalse(guard.isValid(new double[]{0.99, 0.01, 0.0}), "Violates bounds");
        double[] enforced = guard.enforce(new double[]{1.0, 0.0, 0.0});
        TestAssert.assertTrue(guard.isValid(enforced), "Enforced distribution is valid");
    }

    private static void testExplorationBudgetTracker() {
        ExplorationBudgetTracker tracker = new ExplorationBudgetTracker(10.0);
        TestAssert.assertTrue(tracker.tryConsume(4.0), "First consume allowed");
        TestAssert.assertTrue(tracker.tryConsume(6.0), "Second consume hits cap");
        TestAssert.assertFalse(tracker.tryConsume(1.0), "Over budget rejected");
        TestAssert.assertTrue(tracker.isExhausted(), "Budget exhausted");
        TestAssert.assertNear(1.0, tracker.utilization(), 1e-12, "Full utilization");
        tracker.reset();
        TestAssert.assertNear(10.0, tracker.remaining(), 1e-12, "Reset restores budget");
    }

    private static void testActionFrequencyCapper() {
        ActionFrequencyCapper capper = new ActionFrequencyCapper(2);
        capper.record(0);
        capper.record(0);
        TestAssert.assertFalse(capper.isAllowed(0), "Action 0 capped");
        TestAssert.assertTrue(capper.isAllowed(1), "Action 1 still allowed");
        double[] masked = capper.maskProbabilities(new double[]{0.6, 0.4});
        TestAssert.assertNear(0.0, masked[0], 1e-12, "Capped action zeroed");
        TestAssert.assertNear(1.0, masked[1], 1e-12, "Remaining action renormalized");
    }

    private static void testFallbackPolicyRouter() {
        SafetyConstraintGuard guard = new SafetyConstraintGuard(0.05, 0.90, 1e-6);
        FallbackPolicyRouter router = new FallbackPolicyRouter(guard, 2);
        double[] safe = {0.5, 0.5};
        double[] bad = {Double.NaN, 0.5};
        double[] out1 = router.route(bad, safe);
        TestAssert.assertTrue(guard.isValid(out1), "Fallback returns valid distribution");
        TestAssert.assertFalse(router.isCircuitOpen(), "Circuit still closed after 1 failure");
        router.route(bad, safe);
        TestAssert.assertTrue(router.isCircuitOpen(), "Circuit opens after 2 failures");
        router.resetCircuit();
        TestAssert.assertFalse(router.isCircuitOpen(), "Circuit reset closes breaker");
    }

    private static void testShadowModeComparator() {
        ShadowModeComparator cmp = new ShadowModeComparator();
        cmp.record(new double[]{0.7, 0.3}, new double[]{0.7, 0.3});
        cmp.record(new double[]{0.2, 0.8}, new double[]{0.6, 0.4});
        TestAssert.assertEquals(2, cmp.totalDecisions(), "Two recorded decisions");
        TestAssert.assertNear(0.5, cmp.agreementRate(), 1e-12, "Half exact agreements");
        TestAssert.assertTrue(cmp.meanJsDivergence() > 0.0, "Positive JS divergence");
        TestAssert.assertNear(0.4, cmp.maxProbabilityShift(), 1e-12, "Max shift = 0.4");
    }
}
