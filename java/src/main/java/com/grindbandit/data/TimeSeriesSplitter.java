package com.grindbandit.data;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;

/**
 * Forward-chaining (expanding and rolling window) time-series splitters preventing
 * temporal leakage in sequential bandit evaluation.
 */
public final class TimeSeriesSplitter {

    private TimeSeriesSplitter() {
    }

    public static List<StratifiedSplitter.Split> expandingWindow(
            int totalLength, int initialTrainSize, int testSize, int stepSize) {
        MathGuards.requirePositiveInt(totalLength, "totalLength");
        MathGuards.requirePositiveInt(initialTrainSize, "initialTrainSize");
        MathGuards.requirePositiveInt(testSize, "testSize");
        MathGuards.requirePositiveInt(stepSize, "stepSize");
        List<StratifiedSplitter.Split> splits = new ArrayList<>();
        for (int trainEnd = initialTrainSize; trainEnd + testSize <= totalLength; trainEnd += stepSize) {
            int[] tr = range(0, trainEnd);
            int[] te = range(trainEnd, trainEnd + testSize);
            splits.add(new StratifiedSplitter.Split(tr, te));
        }
        return splits;
    }

    public static List<StratifiedSplitter.Split> rollingWindow(
            int totalLength, int trainWindow, int testSize, int stepSize) {
        MathGuards.requirePositiveInt(totalLength, "totalLength");
        MathGuards.requirePositiveInt(trainWindow, "trainWindow");
        MathGuards.requirePositiveInt(testSize, "testSize");
        MathGuards.requirePositiveInt(stepSize, "stepSize");
        List<StratifiedSplitter.Split> splits = new ArrayList<>();
        for (int trainEnd = trainWindow; trainEnd + testSize <= totalLength; trainEnd += stepSize) {
            int[] tr = range(trainEnd - trainWindow, trainEnd);
            int[] te = range(trainEnd, trainEnd + testSize);
            splits.add(new StratifiedSplitter.Split(tr, te));
        }
        return splits;
    }

    private static int[] range(int start, int end) {
        int[] out = new int[end - start];
        for (int i = 0; i < out.length; i++) {
            out[i] = start + i;
        }
        return out;
    }
}
