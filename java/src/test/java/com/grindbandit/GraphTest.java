package com.grindbandit;

import com.grindbandit.graph.GraphCentralityMetrics;
import com.grindbandit.graph.ShortestPathSolver;
import com.grindbandit.graph.SkillDependencyGraph;
import com.grindbandit.graph.StronglyConnectedComponents;

import java.util.List;
import java.util.Set;

/**
 * Unit tests for com.grindbandit.graph algorithms.
 */
public final class GraphTest {

    public static void runAll() {
        testSkillDependencyGraph();
        testShortestPathSolver();
        testPageRank();
        testStronglyConnectedComponents();
    }

    private static void testSkillDependencyGraph() {
        SkillDependencyGraph g = new SkillDependencyGraph()
                .addPrerequisite("arrays", "dp")
                .addPrerequisite("recursion", "dp")
                .addPrerequisite("dp", "bitmask_dp");
        TestAssert.assertFalse(g.isReady("dp", Set.of("arrays")), "Needs both prereqs");
        TestAssert.assertTrue(g.isReady("dp", Set.of("arrays", "recursion")), "Ready when mastered");
        List<String> frontier = g.readyFrontier(Set.of("arrays", "recursion"));
        TestAssert.assertEquals(List.of("dp"), frontier, "Ready frontier is dp");
        List<String> missing = g.missingAncestors("bitmask_dp", Set.of("arrays"));
        TestAssert.assertEquals(List.of("dp", "recursion"), missing, "Missing ancestors sorted");
        TestAssert.assertEquals(4, g.topologicalOrder().size(), "Topological order size");
    }

    private static void testShortestPathSolver() {
        double[][] adj = {
                {0.0, 2.0, 10.0},
                {0.0, 0.0, 3.0},
                {0.0, 0.0, 0.0}
        };
        ShortestPathSolver.PathResult res = ShortestPathSolver.dijkstra(adj, 0);
        TestAssert.assertNear(5.0, res.distances[2], 1e-12, "Shortest path 0->1->2 = 5");
        int[] path = res.reconstructPath(2);
        TestAssert.assertEquals(3, path.length, "Path has 3 nodes");
        TestAssert.assertEquals(1, path[1], "Middle node is 1");
    }

    private static void testPageRank() {
        double[][] adj = {
                {0.0, 1.0, 0.0},
                {0.0, 0.0, 1.0},
                {1.0, 0.0, 0.0}
        };
        double[] pr = GraphCentralityMetrics.pageRank(adj, 0.85, 100, 1e-10);
        TestAssert.assertNear(1.0 / 3.0, pr[0], 1e-6, "Symmetric cycle uniform PageRank");
        TestAssert.assertNear(1.0, pr[0] + pr[1] + pr[2], 1e-9, "PageRank sums to 1");
    }

    private static void testStronglyConnectedComponents() {
        List<List<Integer>> adj = List.of(
                List.of(1),
                List.of(0, 2),
                List.of());
        List<List<Integer>> sccs = StronglyConnectedComponents.compute(adj);
        TestAssert.assertEquals(2, sccs.size(), "Two SCCs: {0,1} and {2}");
    }
}
