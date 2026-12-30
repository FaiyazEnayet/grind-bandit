package com.grindbandit.monitoring;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Evaluates declarative upper/lower threshold alert rules against live metric
 * snapshots and emits structured severity findings.
 */
public final class MetricAlertEvaluator {

    public enum Severity { INFO, WARN, CRITICAL }

    public static final class Rule {
        public final String metric;
        public final double minValue;
        public final double maxValue;
        public final Severity severity;

        public Rule(String metric, double minValue, double maxValue, Severity severity) {
            this.metric = metric;
            this.minValue = minValue;
            this.maxValue = maxValue;
            this.severity = severity;
        }
    }

    public static final class Alert {
        public final String metric;
        public final double observed;
        public final Severity severity;
        public final String message;

        public Alert(String metric, double observed, Severity severity, String message) {
            this.metric = metric;
            this.observed = observed;
            this.severity = severity;
            this.message = message;
        }
    }

    private final List<Rule> rules = new ArrayList<>();

    public MetricAlertEvaluator addRule(String metric, double minValue, double maxValue, Severity severity) {
        rules.add(new Rule(metric, minValue, maxValue, severity));
        return this;
    }

    public List<Alert> evaluate(Map<String, Double> metrics) {
        List<Alert> alerts = new ArrayList<>();
        for (Rule r : rules) {
            Double val = metrics.get(r.metric);
            if (val == null || Double.isNaN(val)) continue;
            if (val < r.minValue) {
                alerts.add(new Alert(r.metric, val, r.severity,
                        r.metric + " below floor " + r.minValue + " (observed " + val + ")"));
            } else if (val > r.maxValue) {
                alerts.add(new Alert(r.metric, val, r.severity,
                        r.metric + " above ceiling " + r.maxValue + " (observed " + val + ")"));
            }
        }
        return alerts;
    }
}
