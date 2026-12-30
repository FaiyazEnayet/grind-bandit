package com.grindbandit.text;

import java.util.List;

/**
 * Fluent builder for structured Markdown diagnostic reports containing
 * headings, key-value summaries, callouts, code blocks, and tables.
 */
public final class MarkdownReportBuilder {

    private final StringBuilder sb = new StringBuilder();

    public MarkdownReportBuilder title(String text) {
        sb.append("# ").append(text).append("\n\n");
        return this;
    }

    public MarkdownReportBuilder section(String heading) {
        sb.append("## ").append(heading).append("\n\n");
        return this;
    }

    public MarkdownReportBuilder subSection(String heading) {
        sb.append("### ").append(heading).append("\n\n");
        return this;
    }

    public MarkdownReportBuilder paragraph(String text) {
        sb.append(text).append("\n\n");
        return this;
    }

    public MarkdownReportBuilder bullet(String text) {
        sb.append("- ").append(text).append('\n');
        return this;
    }

    public MarkdownReportBuilder blankLine() {
        sb.append('\n');
        return this;
    }

    public MarkdownReportBuilder keyValue(String key, String value) {
        sb.append("- **").append(key).append("**: ").append(value).append('\n');
        return this;
    }

    public MarkdownReportBuilder codeBlock(String language, String content) {
        sb.append("```").append(language == null ? "" : language).append('\n');
        sb.append(content);
        if (!content.endsWith("\n")) {
            sb.append('\n');
        }
        sb.append("```\n\n");
        return this;
    }

    public MarkdownReportBuilder table(
            List<String> headers, List<List<String>> rows, List<TableFormatter.Alignment> alignments) {
        sb.append(TableFormatter.renderMarkdown(headers, rows, alignments)).append('\n');
        return this;
    }

    public String build() {
        return sb.toString();
    }
}
