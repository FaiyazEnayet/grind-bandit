package com.grindbandit.sim;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.model.Difficulty;
import com.grindbandit.model.Problem;
import java.util.ArrayList;
import java.util.List;

/**
 * Deterministic generator of realistic LeetCode-style practice problem banks
 * spanning core algorithmic topics and difficulty tiers.
 */
public final class SyntheticProblemBank {

    public static final List<String> DEFAULT_TOPICS = List.of(
            "arrays",
            "hash_map",
            "two_pointers",
            "sliding_window",
            "stack",
            "binary_search",
            "linked_list",
            "trees",
            "graphs",
            "dynamic_programming",
            "greedy",
            "heap");

    private static final String[] FAMILIES = {
        "linear_scan", "search_and_order", "pointer_structure",
        "graph_traversal", "optimal_substructure", "priority_scheduling"
    };

    private SyntheticProblemBank() {
    }

    public static List<Problem> generate(int size, long seed) {
        return generate(size, DEFAULT_TOPICS, seed);
    }

    public static List<Problem> generate(int size, List<String> topics, long seed) {
        MathGuards.requirePositiveInt(size, "size");
        MathGuards.requireNonEmpty(topics, "topics");
        DeterministicRng rng = new DeterministicRng(seed);
        List<Problem> problems = new ArrayList<>(size);
        Difficulty[] tiers = Difficulty.values();

        for (int i = 0; i < size; i++) {
            int id = 100 + i;
            double u = rng.nextDouble();
            Difficulty diff;
            if (u < 0.35) {
                diff = tiers[0];
            } else if (u < 0.80) {
                diff = tiers[1];
            } else {
                diff = tiers[2];
            }
            int numTopics = rng.nextDouble() < 0.55 ? 2 : 1;
            List<String> chosen = new ArrayList<>(numTopics);
            String first = topics.get(rng.nextInt(topics.size()));
            chosen.add(first);
            if (numTopics == 2 && topics.size() > 1) {
                String second = first;
                while (second.equals(first)) {
                    second = topics.get(rng.nextInt(topics.size()));
                }
                chosen.add(second);
            }
            String family = FAMILIES[i % FAMILIES.length];
            String title = diff.label() + " " + first + " Problem " + id;
            problems.add(new Problem(id, title, diff, chosen, family));
        }
        return problems;
    }
}
