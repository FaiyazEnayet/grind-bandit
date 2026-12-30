package com.grindbandit.stats.hypothesis;

import java.util.Arrays;

/**
 * Levene and Brown-Forsythe tests for homogeneity of variances across groups.
 * Brown-Forsythe uses group medians as the center for robustness to skew.
 */
public final class LeveneTest {

    public enum Center {
        MEAN,
        MEDIAN
    }

    private LeveneTest() {}

    public static AnovaOneWay.Result test(double[][] groups, Center center) {
        if (groups == null || groups.length < 2) {
            throw new IllegalArgumentException("At least two groups are required");
        }
        double[][] deviations = new double[groups.length][];
        for (int g = 0; g < groups.length; g++) {
            double[] arr = groups[g];
            if (arr == null || arr.length < 2) {
                throw new IllegalArgumentException("Each group must have at least 2 observations");
            }
            double c = center == Center.MEDIAN ? median(arr) : mean(arr);
            deviations[g] = new double[arr.length];
            for (int i = 0; i < arr.length; i++) {
                deviations[g][i] = Math.abs(arr[i] - c);
            }
        }
        return AnovaOneWay.test(deviations);
    }

    public static AnovaOneWay.Result brownForsythe(double[][] groups) {
        return test(groups, Center.MEDIAN);
    }

    private static double mean(double[] arr) {
        double s = 0.0;
        for (double v : arr) s += v;
        return s / arr.length;
    }

    private static double median(double[] arr) {
        double[] copy = Arrays.copyOf(arr, arr.length);
        Arrays.sort(copy);
        int mid = copy.length / 2;
        return copy.length % 2 == 0 ? 0.5 * (copy[mid - 1] + copy[mid]) : copy[mid];
    }
}
