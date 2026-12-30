package com.grindbandit.simulation;

import com.grindbandit.math.MathGuards;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Directed Acyclic Graph (DAG) representing topic prerequisite structure,
 * topological ordering, mastery-gated unlocking, and frontier discovery.
 */
public final class CurriculumGraph {

    private final Map<String, Set<String>> prerequisites = new LinkedHashMap<>();
    private final Map<String, Set<String>> dependents = new LinkedHashMap<>();

    public CurriculumGraph() {
    }

    public CurriculumGraph addTopic(String topic) {
        MathGuards.requireNonBlank(topic, "topic");
        prerequisites.computeIfAbsent(topic, k -> new LinkedHashSet<>());
        dependents.computeIfAbsent(topic, k -> new LinkedHashSet<>());
        return this;
    }

    public CurriculumGraph addPrerequisite(String prerequisite, String topic) {
        addTopic(prerequisite);
        addTopic(topic);
        if (prerequisite.equals(topic)) {
            throw new IllegalArgumentException("Self-dependency not allowed: " + topic);
        }
        prerequisites.get(topic).add(prerequisite);
        dependents.get(prerequisite).add(topic);
        return this;
    }

    public List<String> topologicalOrder() {
        Map<String, Integer> inDegree = new LinkedHashMap<>();
        Deque<String> queue = new ArrayDeque<>();
        for (Map.Entry<String, Set<String>> e : prerequisites.entrySet()) {
            int deg = e.getValue().size();
            inDegree.put(e.getKey(), deg);
            if (deg == 0) {
                queue.addLast(e.getKey());
            }
        }
        List<String> order = new ArrayList<>();
        while (!queue.isEmpty()) {
            String curr = queue.removeFirst();
            order.add(curr);
            for (String next : dependents.getOrDefault(curr, Collections.emptySet())) {
                int rem = inDegree.get(next) - 1;
                inDegree.put(next, rem);
                if (rem == 0) {
                    queue.addLast(next);
                }
            }
        }
        if (order.size() != prerequisites.size()) {
            throw new IllegalStateException("Curriculum graph contains a cycle");
        }
        return order;
    }

    /**
     * Returns all unmastered topics whose prerequisites all meet {@code masteryThreshold}.
     */
    public List<String> unlockedFrontier(Map<String, Double> mastery, double masteryThreshold) {
        MathGuards.requireProbability(masteryThreshold, "masteryThreshold");
        List<String> frontier = new ArrayList<>();
        for (String topic : prerequisites.keySet()) {
            double m = mastery.getOrDefault(topic, 0.0);
            if (m >= masteryThreshold) {
                continue;
            }
            boolean ready = true;
            for (String pre : prerequisites.get(topic)) {
                if (mastery.getOrDefault(pre, 0.0) < masteryThreshold) {
                    ready = false;
                    break;
                }
            }
            if (ready) {
                frontier.add(topic);
            }
        }
        return frontier;
    }

    public Set<String> prerequisitesOf(String topic) {
        return Collections.unmodifiableSet(prerequisites.getOrDefault(topic, Collections.emptySet()));
    }

    public Set<String> dependentsOf(String topic) {
        return Collections.unmodifiableSet(dependents.getOrDefault(topic, Collections.emptySet()));
    }

    public int topicCount() {
        return prerequisites.size();
    }
}
