package com.grindbandit;

import com.grindbandit.text.AsciiChartRenderer;
import com.grindbandit.text.MarkdownReportBuilder;
import com.grindbandit.text.StructuredDiffFormatter;
import com.grindbandit.text.TableFormatter;

import java.util.List;
import java.util.Map;

/**
 * Unit tests for com.grindbandit.text formatting utilities.
 */
public final class TextFormattingTest {

    public static void runAll() {
        testTableFormatter();
        testMarkdownReportBuilder();
        testAsciiChartRenderer();
        testStructuredDiffFormatter();
    }

    private static void testTableFormatter() {
        String md = TableFormatter.renderMarkdown(
                List.of("Policy", "Reward"),
                List.of(List.of("ucb1", "0.75"), List.of("ts", "0.82")),
                List.of(TableFormatter.Alignment.LEFT, TableFormatter.Alignment.RIGHT));
        TestAssert.assertTrue(md.contains("| Policy | Reward |"), "Header row");
        TestAssert.assertTrue(md.contains("---:"), "Right alignment separator");
        String bar = TableFormatter.renderAsciiBarChart(List.of("a", "b"), new double[]{1.0, 2.0}, 10);
        TestAssert.assertTrue(bar.contains("##########"), "Full bar rendered");
    }

    private static void testMarkdownReportBuilder() {
        String doc = new MarkdownReportBuilder()
                .title("Bandit Report")
                .section("Summary")
                .keyValue("Policy", "LinUCB")
                .bullet("Verified parity")
                .codeBlock("json", "{\"ok\":true}")
                .build();
        TestAssert.assertTrue(doc.startsWith("# Bandit Report"), "Markdown title");
        TestAssert.assertTrue(doc.contains("## Summary"), "Markdown section");
        TestAssert.assertTrue(doc.contains("```json"), "Code block language");
    }

    private static void testAsciiChartRenderer() {
        String spark = AsciiChartRenderer.sparkline(new double[]{0.0, 1.0, 2.0, 3.0});
        TestAssert.assertEquals(4, spark.length(), "Sparkline length matches input");
        String hist = AsciiChartRenderer.histogram(new double[]{1.0, 1.1, 2.0, 3.0}, 3, 10);
        TestAssert.assertTrue(hist.contains("#"), "Histogram renders bars");
    }

    private static void testStructuredDiffFormatter() {
        String diff = StructuredDiffFormatter.diffMaps(
                Map.of("a", "1", "b", "2"),
                Map.of("a", "1", "b", "3", "c", "4"));
        TestAssert.assertTrue(diff.contains("~ b: 2 -> 3"), "Modified entry");
        TestAssert.assertTrue(diff.contains("+ c = 4"), "Added entry");
        String numDiff = StructuredDiffFormatter.diffNumericMaps(
                Map.of("reward", 0.50), Map.of("reward", 0.55), 1e-6);
        TestAssert.assertTrue(numDiff.contains("+0.050000"), "Numeric delta shown");
    }
}
