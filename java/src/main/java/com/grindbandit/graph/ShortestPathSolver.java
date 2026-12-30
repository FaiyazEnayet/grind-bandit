package com.grindbandit.graph;

import java.util.Arrays;
import java.util.Comparator;
import java.util.PriorityQueue;

/**
 * Dijkstra shortest-path solver for non-negative weighted directed graphs
 * with path reconstruction and reachability queries.
 */
public final class ShortestPathSolver {

    public static final class PathResult {
        public final double[] distances;
        public final int[] predecessors;

        public PathResult(double[] distances, int[] predecessors) {
            this.distances = distances;
            this.predecessors = predecessors;
        }

        public int[] reconstructPath(int target) {
            if (!Double.isFinite(distances[target])) {
                return new int[0];
            }
            int count = 0;
            for (int cur = target; cur != -1; cur = predecessors[cur]) {
                count++;
            }
            int[] path = new int[count];
            int idx = count - 1;
            for (int cur = target; cur != -1; cur = predecessors[cur]) {
                path[idx--] = cur;
            }
            return path;
        }
    }

    private ShortestPathSolver() {}

    public static PathResult dijkstra(double[][] adjacencyWeights, int source) {
        int n = adjacencyWeights.length;
        double[] dist = new double[n];
        int[] prev = new int[n];
        boolean[] visited = new boolean[n];
        Arrays.fill(dist, Double.POSITIVE_INFINITY);
        Arrays.fill(prev, -1);
        dist[source] = 0.0;

        PriorityQueue<Integer> pq = new PriorityQueue<>(Comparator.comparingDouble(i -> dist[i]));
        pq.add(source);

        while (!pq.isEmpty()) {
            int u = pq.poll();
            if (visited[u]) continue;
            visited[u] = true;
            for (int v = 0; v < n; v++) {
                double w = adjacencyWeights[u][v];
                if (w > 0.0 && Double.isFinite(w)) {
                    double alt = dist[u] + w;
                    if (alt < dist[v]) {
                        dist[v] = alt;
                        prev[v] = u;
                        pq.add(v);
                    }
                }
            }
        }
        return new PathResult(dist, prev);
    }
}
