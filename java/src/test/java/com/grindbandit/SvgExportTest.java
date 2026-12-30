package com.grindbandit;

import com.grindbandit.io.export.SvgBarChartBuilder;
import com.grindbandit.io.export.SvgLineChartBuilder;

/**
 * Unit tests for self-contained SVG chart builders.
 */
public final class SvgExportTest {

    private SvgExportTest() {}

    public static void runAll() {
        String bar = new SvgBarChartBuilder("Policy Rewards", 480, 260)
                .addBar("LinUCB", 0.72)
                .addBar("EpsGreedy", 0.61)
                .color("#059669")
                .render();
        TestAssert.assertTrue(bar.startsWith("<svg"), "Valid SVG bar header");
        TestAssert.assertTrue(bar.contains("LinUCB"), "Contains label");
        TestAssert.assertTrue(bar.endsWith("</svg>"), "Valid SVG bar closing tag");

        String line = new SvgLineChartBuilder("Cumulative Regret", 520, 280)
                .addSeries("LinUCB", new double[]{0.5, 0.9, 1.2, 1.4})
                .addSeries("Random", new double[]{0.8, 1.7, 2.6, 3.5})
                .render();
        TestAssert.assertTrue(line.contains("<polyline"), "Contains polyline");
        TestAssert.assertTrue(line.contains("Random"), "Contains legend series");
    }
}
