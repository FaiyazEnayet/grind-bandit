package com.grindbandit.reporting;

import java.util.ArrayList;
import java.util.List;

/**
 * Composes self-contained static HTML experiment reports with KPI cards,
 * SVG charts, and diagnostic metric tables.
 */
public final class HtmlSummaryReport {

    private final String title;
    private final List<String> kpis = new ArrayList<>();
    private final List<String> sections = new ArrayList<>();

    public HtmlSummaryReport(String title) {
        this.title = title;
    }

    public HtmlSummaryReport addKpi(String label, String value) {
        kpis.add(String.format(
                "<div style='border:1px solid #e5e7eb;border-radius:8px;padding:12px 16px;background:#f9fafb'>"
                + "<div style='font-size:12px;color:#6b7280'>%s</div>"
                + "<div style='font-size:20px;font-weight:600;color:#111827'>%s</div></div>",
                escape(label), escape(value)));
        return this;
    }

    public HtmlSummaryReport addSection(String heading, String innerHtml) {
        sections.add(String.format(
                "<section style='margin-top:24px'><h2 style='font-size:16px;color:#111827'>%s</h2>%s</section>",
                escape(heading), innerHtml));
        return this;
    }

    public String render() {
        StringBuilder sb = new StringBuilder();
        sb.append("<!doctype html><html><head><meta charset='utf-8'><title>")
                .append(escape(title)).append("</title></head>")
                .append("<body style='font-family:system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#111827'>")
                .append("<h1>").append(escape(title)).append("</h1>")
                .append("<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px'>");
        for (String kpi : kpis) sb.append(kpi);
        sb.append("</div>");
        for (String sec : sections) sb.append(sec);
        sb.append("</body></html>");
        return sb.toString();
    }

    private static String escape(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;");
    }
}
