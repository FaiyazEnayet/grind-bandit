package com.grindbandit.graph;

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
 * Directed prerequisite graph for curriculum skill trees supporting readiness
 * checks, missing-prerequisite resolution, and topological ordering.
 */
public final class SkillDependencyGraph {

    private final Set<String> skills = new LinkedHashSet<>();
    private final Map<String, Set<String>> prerequisites = new LinkedHashMap<>();
    private final Map<String, Set<String>> dependents = new LinkedHashMap<>();

    public SkillDependencyGraph addSkill(String skill) {
        skills.add(skill);
        prerequisites.computeIfAbsent(skill, k -> new LinkedHashSet<>());
        dependents.computeIfAbsent(skill, k -> new LinkedHashSet<>());
        return this;
    }

    public SkillDependencyGraph addPrerequisite(String prerequisite, String skill) {
        addSkill(prerequisite);
        addSkill(skill);
        prerequisites.get(skill).add(prerequisite);
        dependents.get(prerequisite).add(skill);
        return this;
    }

    public Set<String> getPrerequisites(String skill) {
        return Collections.unmodifiableSet(prerequisites.getOrDefault(skill, Collections.emptySet()));
    }

    public Set<String> getDependents(String skill) {
        return Collections.unmodifiableSet(dependents.getOrDefault(skill, Collections.emptySet()));
    }

    public boolean isReady(String skill, Set<String> mastered) {
        for (String pre : getPrerequisites(skill)) {
            if (!mastered.contains(pre)) {
                return false;
            }
        }
        return true;
    }

    public List<String> readyFrontier(Set<String> mastered) {
        List<String> frontier = new ArrayList<>();
        for (String s : skills) {
            if (!mastered.contains(s) && isReady(s, mastered)) {
                frontier.add(s);
            }
        }
        Collections.sort(frontier);
        return frontier;
    }

    public List<String> missingAncestors(String targetSkill, Set<String> mastered) {
        Set<String> needed = new LinkedHashSet<>();
        Deque<String> stack = new ArrayDeque<>(getPrerequisites(targetSkill));
        while (!stack.isEmpty()) {
            String cur = stack.pop();
            if (!mastered.contains(cur) && needed.add(cur)) {
                stack.addAll(getPrerequisites(cur));
            }
        }
        List<String> out = new ArrayList<>(needed);
        Collections.sort(out);
        return out;
    }

    public List<String> topologicalOrder() {
        Map<String, Integer> indeg = new LinkedHashMap<>();
        for (String s : skills) {
            indeg.put(s, prerequisites.get(s).size());
        }
        Deque<String> q = new ArrayDeque<>();
        for (Map.Entry<String, Integer> e : indeg.entrySet()) {
            if (e.getValue() == 0) q.add(e.getKey());
        }
        List<String> order = new ArrayList<>();
        while (!q.isEmpty()) {
            String cur = q.poll();
            order.add(cur);
            for (String dep : dependents.get(cur)) {
                int nd = indeg.get(dep) - 1;
                indeg.put(dep, nd);
                if (nd == 0) q.add(dep);
            }
        }
        if (order.size() != skills.size()) {
            throw new IllegalStateException("Cycle detected in skill dependency graph");
        }
        return order;
    }
}
