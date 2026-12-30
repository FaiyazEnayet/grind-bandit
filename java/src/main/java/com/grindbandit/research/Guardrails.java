package com.grindbandit.research;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.Difficulty;
import com.grindbandit.model.Problem;
import com.grindbandit.sim.SimulationRunner;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

/**
 * Policy safety and fairness guardrails matching {@code grindbandit.research.guardrails}.
 *
 * <p>Checks whether a challenger policy starves Hard problems, starves rare
 * topics, collapses novelty, overruns the session time budget, or concentrates
 * recommendations on too small a subset of the problem bank.
 */
public final class Guardrails {

    public static final double DEFAULT_MIN_HARD_FRACTION = 0.08;
    public static final double DEFAULT_MIN_RARE_TOPIC_FRACTION = 0.05;
    public static final double DEFAULT_MAX_BUDGET_OVERRUN = 0.20;
    public static final double DEFAULT_MIN_UNIQUE_RATIO = 0.25;
    public static final double DEFAULT_MAX_TOPIC_SHARE = 0.45;
    public static final double DEFAULT_MIN_NOVELTY_FRACTION = 0.15;

    public record Config(
            double minHardFraction,
            double minRareTopicFraction,
            double maxBudgetOverrun,
            double minUniqueProblemRatio,
            double maxSingleTopicShare,
            double minNoveltyFraction) {

        public Config {
            MathGuards.requireProbability(minHardFraction, "minHardFraction");
            MathGuards.requireProbability(minRareTopicFraction, "minRareTopicFraction");
            MathGuards.requireProbability(maxBudgetOverrun, "maxBudgetOverrun");
            MathGuards.requireProbability(minUniqueProblemRatio, "minUniqueProblemRatio");
            MathGuards.requireProbability(maxSingleTopicShare, "maxSingleTopicShare");
            MathGuards.requireProbability(minNoveltyFraction, "minNoveltyFraction");
        }

        public static Config defaults() {
            return new Config(
                    DEFAULT_MIN_HARD_FRACTION,
                    DEFAULT_MIN_RARE_TOPIC_FRACTION,
                    DEFAULT_MAX_BUDGET_OVERRUN,
                    DEFAULT_MIN_UNIQUE_RATIO,
                    DEFAULT_MAX_TOPIC_SHARE,
                    DEFAULT_MIN_NOVELTY_FRACTION);
        }
    }

    public record CheckResult(
            String checkName,
            boolean passed,
            double observed,
            double threshold,
            String detail) {
    }

    public record GuardrailReport(
            boolean passedAll,
            List<CheckResult> checks,
            List<String> failures,
            Map<String, Double> difficultyShares,
            Map<String, Double> topicShares,
            double uniqueProblemRatio,
            double hardFraction,
            double rareTopicFraction,
            double budgetOverrunFraction,
            double noveltyFraction) {

        public GuardrailReport {
            checks = List.copyOf(checks);
            failures = List.copyOf(failures);
            difficultyShares = Map.copyOf(difficultyShares);
            topicShares = Map.copyOf(topicShares);
        }
    }

    private Guardrails() {
    }

    /**
     * Evaluates every guardrail against a simulation trace and problem bank.
     */
    public static GuardrailReport evaluate(
            List<SimulationRunner.StepTrace> trace,
            List<Problem> bank,
            double budgetMinutes,
            Set<String> rareTopics,
            Config config) {
        MathGuards.requireNonNull(trace, "trace");
        MathGuards.requireNonEmpty(bank, "bank");
        MathGuards.requirePositive(budgetMinutes, "budgetMinutes");
        MathGuards.requireNonNull(config, "config");

        Map<Integer, Problem> byId = new LinkedHashMap<>();
        for (Problem p : bank) {
            byId.put(p.id(), p);
        }

        int n = trace.size();
        if (n == 0) {
            List<CheckResult> emptyChecks = List.of(
                    new CheckResult("non_empty_trace", false, 0.0, 1.0, "No selections recorded"));
            return new GuardrailReport(false, emptyChecks, List.of("empty trace"),
                    Map.of(), Map.of(), 0.0, 0.0, 0.0, 0.0, 0.0);
        }

        Map<String, Integer> diffCounts = new TreeMap<>();
        Map<String, Integer> topicCounts = new TreeMap<>();
        Map<Integer, Integer> problemCounts = new LinkedHashMap<>();
        int hardCount = 0;
        int rareCount = 0;
        int overruns = 0;
        int novelCount = 0;
        int totalTopicMentions = 0;

        for (SimulationRunner.StepTrace step : trace) {
            diffCounts.merge(step.difficulty(), 1, Integer::sum);
            if (Difficulty.HARD.label().equals(step.difficulty())) {
                hardCount++;
            }
            if (step.durationMinutes() > budgetMinutes) {
                overruns++;
            }
            int prevCount = problemCounts.getOrDefault(step.problemId(), 0);
            if (prevCount == 0) {
                novelCount++;
            }
            problemCounts.put(step.problemId(), prevCount + 1);

            Problem p = byId.get(step.problemId());
            if (p != null) {
                boolean hasRare = false;
                for (String topic : p.topics()) {
                    topicCounts.merge(topic, 1, Integer::sum);
                    totalTopicMentions++;
                    if (rareTopics != null && rareTopics.contains(topic)) {
                        hasRare = true;
                    }
                }
                if (hasRare) {
                    rareCount++;
                }
            }
        }

        Map<String, Double> diffShares = new TreeMap<>();
        for (Map.Entry<String, Integer> e : diffCounts.entrySet()) {
            diffShares.put(e.getKey(), (double) e.getValue() / n);
        }

        Map<String, Double> topicShares = new TreeMap<>();
        double maxTopicShare = 0.0;
        String dominantTopic = "";
        for (Map.Entry<String, Integer> e : topicCounts.entrySet()) {
            double share = totalTopicMentions == 0 ? 0.0 : (double) e.getValue() / totalTopicMentions;
            topicShares.put(e.getKey(), share);
            if (share > maxTopicShare) {
                maxTopicShare = share;
                dominantTopic = e.getKey();
            }
        }

        double hardFrac = (double) hardCount / n;
        double rareFrac = (double) rareCount / n;
        double overrunFrac = (double) overruns / n;
        double uniqueRatio = (double) problemCounts.size() / n;
        double noveltyFrac = (double) novelCount / n;

        List<CheckResult> checks = new ArrayList<>();
        List<String> failures = new ArrayList<>();

        addMinCheck(checks, failures, "hard_difficulty_floor", hardFrac, config.minHardFraction(),
                "Hard problem share below floor");
        if (rareTopics != null && !rareTopics.isEmpty()) {
            addMinCheck(checks, failures, "rare_topic_floor", rareFrac, config.minRareTopicFraction(),
                    "Rare topic share below floor");
        }
        addMaxCheck(checks, failures, "budget_overrun_cap", overrunFrac, config.maxBudgetOverrun(),
                "Session budget overrun fraction exceeded cap");
        addMinCheck(checks, failures, "unique_problem_diversity", uniqueRatio, config.minUniqueProblemRatio(),
                "Recommendation diversity collapsed below minimum unique ratio");
        addMaxCheck(checks, failures, "topic_concentration_cap", maxTopicShare, config.maxSingleTopicShare(),
                "Dominant topic '" + dominantTopic + "' exceeded concentration cap");
        addMinCheck(checks, failures, "novelty_floor", noveltyFrac, config.minNoveltyFraction(),
                "Novel problem fraction below floor");

        return new GuardrailReport(
                failures.isEmpty(),
                checks,
                failures,
                diffShares,
                topicShares,
                uniqueRatio,
                hardFrac,
                rareFrac,
                overrunFrac,
                noveltyFrac);
    }

    public static GuardrailReport evaluate(
            List<SimulationRunner.StepTrace> trace,
            List<Problem> bank,
            double budgetMinutes,
            Set<String> rareTopics) {
        return evaluate(trace, bank, budgetMinutes, rareTopics, Config.defaults());
    }

    /**
     * Identifies topics appearing in fewer than {@code thresholdFraction} of
     * problems in the bank so rare-topic starvation guardrails can run automatically.
     */
    public static Set<String> detectRareTopics(List<Problem> bank, double thresholdFraction) {
        MathGuards.requireNonEmpty(bank, "bank");
        MathGuards.requireProbability(thresholdFraction, "thresholdFraction");
        Map<String, Integer> counts = new TreeMap<>();
        for (Problem p : bank) {
            for (String t : p.topics()) {
                counts.merge(t, 1, Integer::sum);
            }
        }
        Set<String> rare = new java.util.TreeSet<>();
        int cutoff = Math.max(1, (int) Math.ceil(bank.size() * thresholdFraction));
        for (Map.Entry<String, Integer> e : counts.entrySet()) {
            if (e.getValue() <= cutoff) {
                rare.add(e.getKey());
            }
        }
        return rare;
    }

    private static void addMinCheck(
            List<CheckResult> checks, List<String> failures,
            String name, double obs, double threshold, String message) {
        boolean pass = obs >= threshold;
        checks.add(new CheckResult(name, pass, obs, threshold, pass ? "ok" : message));
        if (!pass) {
            failures.add(String.format("%s: observed %.4f < minimum %.4f (%s)", name, obs, threshold, message));
        }
    }

    private static void addMaxCheck(
            List<CheckResult> checks, List<String> failures,
            String name, double obs, double threshold, String message) {
        boolean pass = obs <= threshold;
        checks.add(new CheckResult(name, pass, obs, threshold, pass ? "ok" : message));
        if (!pass) {
            failures.add(String.format("%s: observed %.4f > maximum %.4f (%s)", name, obs, threshold, message));
        }
    }
}
