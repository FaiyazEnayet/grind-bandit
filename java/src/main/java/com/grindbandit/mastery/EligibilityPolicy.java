package com.grindbandit.mastery;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.model.ProblemState;
import java.util.ArrayList;
import java.util.List;

/**
 * Evaluates spaced-review and novelty eligibility for practice candidates.
 */
public final class EligibilityPolicy {

    public enum EligibilityClass {
        DUE_REVIEW("due_review"),
        NEW_PRACTICE("new_practice"),
        UNSOLVED_RETRY("unsolved_retry"),
        RECENTLY_SOLVED_COOLDOWN("recently_solved_cooldown");

        private final String code;

        EligibilityClass(String code) {
            this.code = code;
        }

        public String code() {
            return code;
        }
    }

    public record Assessment(
            Problem problem,
            boolean eligible,
            EligibilityClass eligibilityClass,
            String reason,
            Double ageDays) {
    }

    private EligibilityPolicy() {
    }

    public static Assessment assess(Problem problem, BanditState state, double nowSeconds) {
        MathGuards.requireNonNull(problem, "problem");
        MathGuards.requireNonNull(state, "state");
        MathGuards.requireFinite(nowSeconds, "nowSeconds");
        double interval = MathGuards.requirePositive(state.reviewIntervalDays(), "reviewIntervalDays");
        ProblemState ps = state.getProblemIfPresent(problem.id());
        if (ps == null || ps.attempts() == 0) {
            return new Assessment(problem, true, EligibilityClass.NEW_PRACTICE,
                    "never attempted", null);
        }
        Double last = ps.lastTs();
        double ageDays = last == null ? interval : (nowSeconds - last) / MasteryModel.SECONDS_PER_DAY;
        if (ps.everSolved()) {
            if (ageDays >= interval) {
                return new Assessment(problem, true, EligibilityClass.DUE_REVIEW,
                        "solved previously and review interval elapsed", ageDays);
            }
            return new Assessment(problem, false, EligibilityClass.RECENTLY_SOLVED_COOLDOWN,
                    "solved within review cooldown interval", ageDays);
        }
        return new Assessment(problem, true, EligibilityClass.UNSOLVED_RETRY,
                "attempted previously but not yet solved", ageDays);
    }

    public static List<Problem> filterEligible(List<Problem> bank, BanditState state, double nowSeconds) {
        List<Problem> eligible = new ArrayList<>();
        for (Problem p : bank) {
            if (assess(p, state, nowSeconds).eligible()) {
                eligible.add(p);
            }
        }
        return eligible;
    }

    public static List<Problem> filterDueReviews(List<Problem> bank, BanditState state, double nowSeconds) {
        List<Problem> due = new ArrayList<>();
        for (Problem p : bank) {
            if (assess(p, state, nowSeconds).eligibilityClass() == EligibilityClass.DUE_REVIEW) {
                due.add(p);
            }
        }
        return due;
    }

    public static boolean isDueReview(Problem problem, BanditState state, double nowSeconds) {
        return assess(problem, state, nowSeconds).eligibilityClass() == EligibilityClass.DUE_REVIEW;
    }
}
