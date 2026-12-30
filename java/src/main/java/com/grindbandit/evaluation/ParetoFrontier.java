package com.grindbandit.evaluation;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

/**
 * Multi-objective Pareto frontier extraction, dominance checking, and
 * 2D hypervolume indicator for reward-vs-regret or accuracy-vs-latency tradeoffs.
 */
public final class ParetoFrontier {

    public record Point(String id, double[] objectives) {
        public Point {
            MathGuards.requireNonBlank(id, "id");
            MathGuards.requireNonEmpty(objectives, "objectives");
            objectives = MathGuards.requireFiniteVector(objectives, "objectives").clone();
        }
    }

    private ParetoFrontier() {
    }

    /**
     * Returns true if {@code a} Pareto-dominates {@code b} assuming all objectives
     * are to be maximized.
     */
    public static boolean dominates(Point a, Point b) {
        double[] oa = a.objectives();
        double[] ob = b.objectives();
        if (oa.length != ob.length) {
            throw new IllegalArgumentException("Objective dimension mismatch");
        }
        boolean strictlyBetter = false;
        for (int i = 0; i < oa.length; i++) {
            if (oa[i] < ob[i]) {
                return false;
            }
            if (oa[i] > ob[i]) {
                strictlyBetter = true;
            }
        }
        return strictlyBetter;
    }

    public static List<Point> extractFront(List<Point> points) {
        MathGuards.requireNonEmpty(points, "points");
        List<Point> front = new ArrayList<>();
        for (int i = 0; i < points.size(); i++) {
            Point candidate = points.get(i);
            boolean dominated = false;
            for (int j = 0; j < points.size(); j++) {
                if (i != j && dominates(points.get(j), candidate)) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                front.add(candidate);
            }
        }
        front.sort(Comparator.comparingDouble(p -> p.objectives()[0]));
        return front;
    }

    /**
     * Exact 2D hypervolume dominated by a non-dominated maximization front
     * relative to {@code referencePoint}.
     */
    public static double hypervolume2D(List<Point> front, double[] referencePoint) {
        MathGuards.requireNonNull(front, "front");
        MathGuards.requireMatchingDimension(referencePoint, 2, "referencePoint");
        List<Point> valid = new ArrayList<>();
        for (Point p : front) {
            if (p.objectives().length != 2) {
                throw new IllegalArgumentException("hypervolume2D requires 2D objectives");
            }
            if (p.objectives()[0] > referencePoint[0] && p.objectives()[1] > referencePoint[1]) {
                valid.add(p);
            }
        }
        if (valid.isEmpty()) {
            return 0.0;
        }
        valid.sort(Comparator.comparingDouble((Point p) -> p.objectives()[0]).reversed());
        double hv = 0.0;
        double maxY = referencePoint[1];
        for (Point p : valid) {
            double x = p.objectives()[0];
            double y = p.objectives()[1];
            if (y > maxY) {
                hv += (x - referencePoint[0]) * (y - maxY);
                maxY = y;
            }
        }
        return hv;
    }

    /**
     * Non-dominated sorting layers (NSGA-II style rank assignment).
     */
    public static List<List<Point>> nonDominatedLayers(List<Point> points) {
        List<Point> remaining = new ArrayList<>(points);
        List<List<Point>> layers = new ArrayList<>();
        while (!remaining.isEmpty()) {
            List<Point> front = extractFront(remaining);
            layers.add(front);
            remaining.removeAll(front);
        }
        return layers;
    }
}
