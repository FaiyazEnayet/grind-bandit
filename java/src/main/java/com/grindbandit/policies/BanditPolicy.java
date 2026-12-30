package com.grindbandit.policies;

import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import java.util.List;

/**
 * Common contract for contextual and non-contextual practice-problem selection policies.
 */
public interface BanditPolicy {

    /**
     * Canonical policy name used in registries, sweeps, and CLI output.
     */
    String name();

    /**
     * Selects a single problem from {@code candidates}, or returns {@code null}
     * if {@code candidates} is empty or no candidate satisfies the policy's
     * feasibility constraint (such as remaining session budget).
     */
    Problem select(
            List<Problem> candidates,
            BanditState state,
            double nowSeconds,
            double budgetMinutes,
            long seed);

    /**
     * Updates any internal policy state after observing an outcome.
     * Stateless policies (those reading directly from {@link BanditState})
     * may treat this as a no-op.
     */
    default void observe(int problemId, double[] context, double reward) {
        // Default no-op for policies backed by BanditState.
    }

    /**
     * Resets any internal policy state held outside {@link BanditState}.
     */
    default void reset() {
        // Default no-op.
    }
}
