package com.grindbandit.research;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.policies.BanditPolicy;
import java.util.Comparator;
import java.util.List;

/**
 * Non-adaptive baseline selection policies matching
 * {@code grindbandit.research.baselines}: uniform random, round-robin, and
 * easy-to-hard difficulty ladder baselines.
 */
public final class Baselines {

    private Baselines() {
    }

    public static BanditPolicy uniformRandom() {
        return new BanditPolicy() {
            @Override
            public String name() {
                return "random_uniform";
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
                return ordered.get(new DeterministicRng(seed).nextInt(ordered.size()));
            }
        };
    }

    public static BanditPolicy roundRobin() {
        return new BanditPolicy() {
            private int cursor = 0;

            @Override
            public String name() {
                return "round_robin";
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
                Problem pick = ordered.get(cursor % ordered.size());
                cursor++;
                return pick;
            }

            @Override
            public void reset() {
                cursor = 0;
            }
        };
    }

    public static BanditPolicy difficultyLadder() {
        return new BanditPolicy() {
            @Override
            public String name() {
                return "difficulty_ladder";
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
                return candidates.stream()
                        .min(Comparator.comparingDouble((Problem p) -> p.difficulty().numericValue())
                                .thenComparingInt(Problem::id))
                        .orElse(null);
            }
        };
    }
}
