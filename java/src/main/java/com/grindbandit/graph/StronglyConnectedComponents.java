package com.grindbandit.graph;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;

/**
 * Tarjan's strongly connected components (SCC) algorithm for identifying
 * cyclic dependencies in curriculum or workflow graphs.
 */
public final class StronglyConnectedComponents {

    private final List<List<Integer>> adj;
    private int index;
    private final int[] indices;
    private final int[] lowlink;
    private final boolean[] onStack;
    private final Deque<Integer> stack = new ArrayDeque<>();
    private final List<List<Integer>> components = new ArrayList<>();

    private StronglyConnectedComponents(List<List<Integer>> adj) {
        this.adj = adj;
        int n = adj.size();
        this.indices = new int[n];
        this.lowlink = new int[n];
        this.onStack = new boolean[n];
        java.util.Arrays.fill(indices, -1);
    }

    public static List<List<Integer>> compute(List<List<Integer>> adjacency) {
        StronglyConnectedComponents solver = new StronglyConnectedComponents(adjacency);
        for (int v = 0; v < adjacency.size(); v++) {
            if (solver.indices[v] == -1) {
                solver.strongConnect(v);
            }
        }
        return solver.components;
    }

    private void strongConnect(int v) {
        indices[v] = index;
        lowlink[v] = index;
        index++;
        stack.push(v);
        onStack[v] = true;

        for (int w : adj.get(v)) {
            if (indices[w] == -1) {
                strongConnect(w);
                lowlink[v] = Math.min(lowlink[v], lowlink[w]);
            } else if (onStack[w]) {
                lowlink[v] = Math.min(lowlink[v], indices[w]);
            }
        }

        if (lowlink[v] == indices[v]) {
            List<Integer> comp = new ArrayList<>();
            while (true) {
                int w = stack.pop();
                onStack[w] = false;
                comp.add(w);
                if (w == v) break;
            }
            components.add(comp);
        }
    }
}
