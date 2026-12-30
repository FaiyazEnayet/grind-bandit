package com.grindbandit.reporting.ext;

import java.util.Locale;
import java.util.Map;

/**
 * Generates a self-contained static HTML audit summary card for off-policy
 * evaluation checks with zero JavaScript dependencies.
 */
public final class PolicyAuditHtmlReport {

    private PolicyAuditHtmlReport() {}

    public static String render(String policyName, boolean passed, Map<String, Double> metrics) {
        String badgeColor = passed ? "#15803d" : "#b91c1c";
        String badgeLabel = passed ? "PASS" : "REVIEW";
        StringBuilder sb = new StringBuilder();
        sb.append("<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>")
          .append(escapeHtml(policyName)).append("</title></head><body style=\"font-family:sans-serif;max-width:720px;margin:2rem auto;\">")
          .append("<h1>").append(escapeHtml(policyName))
          .append(" <span style=\"color:#fff;background:").append(badgeColor)
          .append(";padding:0.2rem 0.6rem;border-radius:4px;font-size:0.9rem;\">")
          .append(badgeLabel).append("</span></h1>")
          .append("<table border=\"1\" cellpadding=\"6\" cellspacing=\"0\" style=\"border-collapse:collapse;width:100%;\">")
          .append("<tr><th align=\"left\">Metric</th><th align=\"right\">Value</th></tr>");
        for (Map.Entry<String, Double> e : metrics.entrySet()) {
            sb.append("<tr><td>").append(escapeHtml(e.getKey()))
              .append("</td><td align=\"right\">")
              .append(String.format(Locale.ROOT, "%.6f", e.getValue()))
              .append("</td></tr>");
        }
        sb.append("</table></body></html>");
        return sb.toString();
    }

    private static String escapeHtml(String s) {
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\"", "&quot;");
    }
}
