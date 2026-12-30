package com.grindbandit.algorithms;

import com.grindbandit.math.MathGuards;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.ArrayDeque;
import java.util.Comparator;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Non-stationary upper-confidence-bound bandits: Sliding-Window UCB (SW-UCB)
 * and Discounted UCB (D-UCB) following Garivier &amp; Moulines (2011).
 */
public final class SlidingWindowUcbPolicy implements BanditPolicy {

    public enum Mode {
        SLIDING_WINDOW,
        DISCOUNTED
    }

    private record Event(int problemId, double reward) {
    }

    private final Mode mode;
    private final int windowSize;
    private final double discountGamma;
    private final double explorationConstant;
    private final Deque<Event> window = new ArrayDeque<>();
    private final Map<Integer, Double> discountedCounts = new HashMap<>();
    private final Map<Integer, Double> discountedSums = new HashMap<>();

    private SlidingWindowUcbPolicy(Mode mode, int windowSize, double discountGamma, double explorationConstant) {
        this.mode = mode;
        this.windowSize = windowSize;
        this.discountGamma = discountGamma;
        this.explorationConstant = MathGuards.requireNonNegative(explorationConstant, "explorationConstant");
    }

    public static SlidingWindowUcbPolicy slidingWindow(int windowSize, double explorationConstant) {
        MathGuards.requirePositiveInt(windowSize, "windowSize");
        return new SlidingWindowUcbPolicy(Mode.SLIDING_WINDOW, windowSize, 1.0, explorationConstant);
    }

    public static SlidingWindowUcbPolicy discounted(double gamma, double explorationConstant) {
        MathGuards.requireOpenInterval(gamma, 0.0, 1.0, "gamma");
        return new SlidingWindowUcbPolicy(Mode.DISCOUNTED, 0, gamma, explorationConstant);
    }

    @Override
    public String name() {
        return mode == Mode.SLIDING_WINDOW ? "sw_ucb" : "discounted_ucb";
    }

    public Mode mode() {
        return mode;
    }

    public double score(int problemId) {
        if (mode == Mode.SLIDING_WINDOW) {
            double sum = 0.0;
            int cnt = 0;
            for (Event ev : window) {
                if (ev.problemId() == problemId) {
                    sum += ev.reward();
                    cnt++;
                }
            }
            if (cnt == 0) {
                return Double.POSITIVE_INFINITY;
            }
            double total = Math.max(1, window.size());
            return (sum / cnt) + explorationConstant * Math.sqrt(Math.log(total) / cnt);
        }
        double n = discountedCounts.getOrDefault(problemId, 0.0);
        if (n <= 1e-12) {
            return Double.POSITIVE_INFINITY;
        }
        double s = discountedSums.getOrDefault(problemId, 0.0);
        double totalN = 0.0;
        for (double c : discountedCounts.values()) {
            totalN += c;
        }
        double bonus = explorationConstant * Math.sqrt(Math.log(Math.max(1.0, totalN)) / n);
        return (s / n) + bonus;
    }

    @Override
    public Problem select(
            List<Problem> candidates,
            BanditState state,
            double nowSeconds,
            double budgetMinutes,
            long seed) {
        if (candidates == null || candidates.isEmpty()) {
            return null;
        }
        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        Problem best = ordered.get(0);
        double bestScore = score(best.id());
        for (int i = 1; i < ordered.size(); i++) {
            Problem p = ordered.get(i);
            double s = score(p.id());
            if (s > bestScore) {
                bestScore = s;
                best = p;
            }
        }
        return best;
    }

    @Override
    public void observe(int problemId, double[] context, double reward) {
        MathGuards.requireFinite(reward, "reward");
        if (mode == Mode.SLIDING_WINDOW) {
            window.addLast(new Event(problemId, reward));
            while (window.size() > windowSize) {
                window.removeFirst();
            }
        } else {
            discountedCounts.replaceAll((k, v) -> v * discountGamma);
            discountedSums.replaceAll((k, v) -> v * discountGamma);
            discountedCounts.merge(problemId, 1.0, Double::sum);
            discountedSums.merge(problemId, reward, Double::sum);
        }
    }

    @Override
    public void reset() {
        window.clear();
        discountedCounts.clear();
        discountedSums.clear();
    }
}
