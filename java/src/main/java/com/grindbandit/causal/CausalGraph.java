package com.grindbandit.causal;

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
 * Lightweight directed acyclic graph (DAG) representation for causal modeling:
 * cycle detection, topological sort, parents/ancestors/descendants, and
 * d-separation checking via the Bayes-Ball algorithm.
 */
public final class CausalGraph {

    private final Set<String> nodes = new LinkedHashSet<>();
    private final Map<String, Set<String>> children = new LinkedHashMap<>();
    private final Map<String, Set<String>> parents = new LinkedHashMap<>();

    public CausalGraph addNode(String node) {
        nodes.add(node);
        children.computeIfAbsent(node, k -> new LinkedHashSet<>());
        parents.computeIfAbsent(node, k -> new LinkedHashSet<>());
        return this;
    }

    public CausalGraph addEdge(String from, String to) {
        addNode(from);
        addNode(to);
        children.get(from).add(to);
        parents.get(to).add(from);
        return this;
    }

    public Set<String> getNodes() {
        return Collections.unmodifiableSet(nodes);
    }

    public Set<String> getParents(String node) {
        return Collections.unmodifiableSet(parents.getOrDefault(node, Collections.emptySet()));
    }

    public Set<String> getChildren(String node) {
        return Collections.unmodifiableSet(children.getOrDefault(node, Collections.emptySet()));
    }

    public List<String> topologicalSort() {
        Map<String, Integer> inDegree = new LinkedHashMap<>();
        for (String n : nodes) {
            inDegree.put(n, parents.get(n).size());
        }
        Deque<String> queue = new ArrayDeque<>();
        for (Map.Entry<String, Integer> e : inDegree.entrySet()) {
            if (e.getValue() == 0) queue.add(e.getKey());
        }
        List<String> order = new ArrayList<>();
        while (!queue.isEmpty()) {
            String cur = queue.poll();
            order.add(cur);
            for (String ch : children.get(cur)) {
                int nd = inDegree.get(ch) - 1;
                inDegree.put(ch, nd);
                if (nd == 0) queue.add(ch);
            }
        }
        if (order.size() != nodes.size()) {
            throw new IllegalStateException("Causal graph contains a directed cycle");
        }
        return order;
    }

    public boolean isAcyclic() {
        try {
            topologicalSort();
            return true;
        } catch (IllegalStateException e) {
            return false;
        }
    }

    public Set<String> ancestors(String node) {
        Set<String> visited = new LinkedHashSet<>();
        Deque<String> stack = new ArrayDeque<>(getParents(node));
        while (!stack.isEmpty()) {
            String cur = stack.pop();
            if (visited.add(cur)) {
                stack.addAll(getParents(cur));
            }
        }
        return visited;
    }

    public Set<String> descendants(String node) {
        Set<String> visited = new LinkedHashSet<>();
        Deque<String> stack = new ArrayDeque<>(getChildren(node));
        while (!stack.isEmpty()) {
            String cur = stack.pop();
            if (visited.add(cur)) {
                stack.addAll(getChildren(cur));
            }
        }
        return visited;
    }

    public boolean isDSeparated(String start, String target, Set<String> conditioned) {
        Set<String> condAncestors = new LinkedHashSet<>(conditioned);
        for (String c : conditioned) {
            condAncestors.addAll(ancestors(c));
        }

        // State: (node, comingFromChild)
        Deque<String> queue = new ArrayDeque<>();
        Set<String> visited = new LinkedHashSet<>();
        queue.add(start + "|1");
        queue.add(start + "|0");

        while (!queue.isEmpty()) {
            String state = queue.poll();
            if (!visited.add(state)) continue;
            int sep = state.lastIndexOf('|');
            String node = state.substring(0, sep);
            boolean fromChild = state.charAt(sep + 1) == '1';
            if (node.equals(target) && !conditioned.contains(node)) {
                return false;
            }
            boolean isCond = conditioned.contains(node);
            if (!isCond && fromChild) {
                for (String p : getParents(node)) queue.add(p + "|1");
                for (String c : getChildren(node)) queue.add(c + "|0");
            } else if (!isCond) {
                for (String c : getChildren(node)) queue.add(c + "|0");
            }
            if (!fromChild && condAncestors.contains(node)) {
                for (String p : getParents(node)) queue.add(p + "|1");
            }
        }
        return true;
    }
}
