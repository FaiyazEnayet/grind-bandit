package com.grindbandit.attribution;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Removal-effect Markov chain attribution estimating each channel's fractional
 * contribution to conversion probability.
 */
public final class MarkovChainAttribution {

    private MarkovChainAttribution() {}

    public static Map<String, Double> attribute(List<List<String>> paths, boolean[] converted) {
        Set<String> channels = new LinkedHashSet<>();
        for (List<String> path : paths) channels.addAll(path);
        List<String> chList = new ArrayList<>(channels);
        int k = chList.size();
        Map<String, Integer> idxMap = new LinkedHashMap<>();
        for (int i = 0; i < k; i++) idxMap.put(chList.get(i), i);

        int startIdx = k;
        int convIdx = k + 1;
        int nullIdx = k + 2;
        int states = k + 3;

        double[][] trans = new double[states][states];
        for (int i = 0; i < paths.size(); i++) {
            List<String> path = paths.get(i);
            int prev = startIdx;
            for (String ch : path) {
                int cur = idxMap.get(ch);
                trans[prev][cur] += 1.0;
                prev = cur;
            }
            trans[prev][converted[i] ? convIdx : nullIdx] += 1.0;
        }
        for (int r = 0; r < states; r++) {
            double rowSum = 0.0;
            for (int c = 0; c < states; c++) rowSum += trans[r][c];
            if (rowSum > 0.0) {
                for (int c = 0; c < states; c++) trans[r][c] /= rowSum;
            }
        }

        double baseProb = simulateConversionProb(trans, startIdx, convIdx, nullIdx, -1, 40);
        double[] removal = new double[k];
        double totalRemoval = 0.0;
        for (int i = 0; i < k; i++) {
            double pWithout = simulateConversionProb(trans, startIdx, convIdx, nullIdx, i, 40);
            removal[i] = Math.max(0.0, baseProb - pWithout);
            totalRemoval += removal[i];
        }

        Map<String, Double> result = new LinkedHashMap<>();
        for (int i = 0; i < k; i++) {
            result.put(chList.get(i), totalRemoval <= 1e-12 ? 0.0 : removal[i] / totalRemoval);
        }
        return result;
    }

    private static double simulateConversionProb(double[][] trans, int startIdx, int convIdx,
                                                 int nullIdx, int removedIdx, int steps) {
        int n = trans.length;
        double[] dist = new double[n];
        dist[startIdx] = 1.0;
        double convertedProb = 0.0;
        for (int s = 0; s < steps; s++) {
            double[] next = new double[n];
            for (int u = 0; u < n; u++) {
                if (u == convIdx || u == nullIdx || u == removedIdx || dist[u] <= 1e-15) continue;
                for (int v = 0; v < n; v++) {
                    if (v == removedIdx) continue;
                    next[v] += dist[u] * trans[u][v];
                }
            }
            convertedProb += next[convIdx];
            next[convIdx] = 0.0;
            dist = next;
        }
        return convertedProb;
    }
}
