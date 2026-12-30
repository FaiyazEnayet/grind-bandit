package com.grindbandit.attribution;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * First-touch, last-touch, and linear multi-touch attribution calculators for
 * multi-step learner or user conversion paths.
 */
public final class LastTouchAttribution {

    private LastTouchAttribution() {}

    public static Map<String, Double> lastTouch(List<List<String>> paths, double[] conversions) {
        Map<String, Double> credit = new LinkedHashMap<>();
        for (int i = 0; i < paths.size(); i++) {
            List<String> path = paths.get(i);
            if (path.isEmpty()) continue;
            String touch = path.get(path.size() - 1);
            credit.merge(touch, conversions[i], Double::sum);
        }
        return credit;
    }

    public static Map<String, Double> firstTouch(List<List<String>> paths, double[] conversions) {
        Map<String, Double> credit = new LinkedHashMap<>();
        for (int i = 0; i < paths.size(); i++) {
            List<String> path = paths.get(i);
            if (path.isEmpty()) continue;
            String touch = path.get(0);
            credit.merge(touch, conversions[i], Double::sum);
        }
        return credit;
    }

    public static Map<String, Double> linear(List<List<String>> paths, double[] conversions) {
        Map<String, Double> credit = new LinkedHashMap<>();
        for (int i = 0; i < paths.size(); i++) {
            List<String> path = paths.get(i);
            if (path.isEmpty()) continue;
            double share = conversions[i] / path.size();
            for (String touch : path) {
                credit.merge(touch, share, Double::sum);
            }
        }
        return credit;
    }
}
