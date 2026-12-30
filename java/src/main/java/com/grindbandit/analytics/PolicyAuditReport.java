package com.grindbandit.analytics;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Generates structured policy safety and reliability audit reports covering
 * propensity clipping rates, effective sample size ratios, calibration error,
 * and rollout readiness gates.
 */
public final class PolicyAuditReport {

    public enum GateStatus {
        PASS,
        WARN,
        FAIL
    }

    public static final class AuditCheck {
        public final String name;
        public final double observedValue;
        public final double warnThreshold;
        public final double failThreshold;
        public final GateStatus status;
        public final String message;

        public AuditCheck(
                String name,
                double observedValue,
                double warnThreshold,
                double failThreshold,
                GateStatus status,
                String message) {
            this.name = name;
            this.observedValue = observedValue;
            this.warnThreshold = warnThreshold;
            this.failThreshold = failThreshold;
            this.status = status;
            this.message = message;
        }
    }

    public static final class AuditSummary {
        public final String policyName;
        public final GateStatus overallStatus;
        public final List<AuditCheck> checks;
        public final int passCount;
        public final int warnCount;
        public final int failCount;

        public AuditSummary(String policyName, List<AuditCheck> checks) {
            this.policyName = policyName;
            this.checks = Collections.unmodifiableList(checks);
            int p = 0;
            int w = 0;
            int f = 0;
            for (AuditCheck c : checks) {
                switch (c.status) {
                    case PASS -> p++;
                    case WARN -> w++;
                    case FAIL -> f++;
                }
            }
            this.passCount = p;
            this.warnCount = w;
            this.failCount = f;
            this.overallStatus = f > 0 ? GateStatus.FAIL : (w > 0 ? GateStatus.WARN : GateStatus.PASS);
        }

        public boolean isReadyForRollout() {
            return overallStatus != GateStatus.FAIL;
        }

        public String toMarkdown() {
            StringBuilder sb = new StringBuilder();
            sb.append("## Policy Audit: ").append(policyName).append('\n');
            sb.append("Overall: **").append(overallStatus).append("** (")
                    .append(passCount).append(" pass, ")
                    .append(warnCount).append(" warn, ")
                    .append(failCount).append(" fail)\n\n");
            sb.append("| Check | Observed | Warn | Fail | Status | Detail |\n");
            sb.append("| --- | ---: | ---: | ---: | --- | --- |\n");
            for (AuditCheck c : checks) {
                sb.append(String.format(
                        "| %s | %.4f | %.4f | %.4f | %s | %s |\n",
                        c.name, c.observedValue, c.warnThreshold, c.failThreshold, c.status, c.message));
            }
            return sb.toString();
        }
    }

    public static final class PolicyMetricsInput {
        public final String policyName;
        public final double sampleCount;
        public final double kishEss;
        public final double maxWeight;
        public final double clippingFraction;
        public final double ece;
        public final double brierScore;
        public final double estimatedLift;
        public final double liftLowerCi;

        public PolicyMetricsInput(
                String policyName,
                double sampleCount,
                double kishEss,
                double maxWeight,
                double clippingFraction,
                double ece,
                double brierScore,
                double estimatedLift,
                double liftLowerCi) {
            this.policyName = policyName;
            this.sampleCount = sampleCount;
            this.kishEss = kishEss;
            this.maxWeight = maxWeight;
            this.clippingFraction = clippingFraction;
            this.ece = ece;
            this.brierScore = brierScore;
            this.estimatedLift = estimatedLift;
            this.liftLowerCi = liftLowerCi;
        }
    }

    private PolicyAuditReport() {}

    public static AuditSummary evaluate(PolicyMetricsInput in) {
        List<AuditCheck> checks = new ArrayList<>();
        double essRatio = in.sampleCount > 0 ? in.kishEss / in.sampleCount : 0.0;

        checks.add(checkLowerIsBad("ESS Ratio", essRatio, 0.25, 0.10,
                essRatio >= 0.25 ? "Sufficient effective sample size" : "Low effective sample size"));
        checks.add(checkHigherIsBad("Max Importance Weight", in.maxWeight, 20.0, 50.0,
                in.maxWeight <= 20.0 ? "Weights within stable range" : "Heavy weight tail detected"));
        checks.add(checkHigherIsBad("Propensity Clip Fraction", in.clippingFraction, 0.05, 0.15,
                in.clippingFraction <= 0.05 ? "Minimal clipping bias" : "Elevated clipping fraction"));
        checks.add(checkHigherIsBad("Expected Calibration Error", in.ece, 0.05, 0.10,
                in.ece <= 0.05 ? "Well-calibrated probabilities" : "Calibration drift detected"));
        checks.add(checkHigherIsBad("Brier Score", in.brierScore, 0.22, 0.30,
                in.brierScore <= 0.22 ? "Strong probability accuracy" : "Weak Brier score"));
        checks.add(checkLowerIsBad("Lift Lower 95% CI", in.liftLowerCi, 0.0, -0.02,
                in.liftLowerCi >= 0.0 ? "Positive lower bound" : "Lower bound crosses zero"));

        return new AuditSummary(in.policyName, checks);
    }

    private static AuditCheck checkHigherIsBad(
            String name, double value, double warn, double fail, String msg) {
        GateStatus status = value > fail ? GateStatus.FAIL : (value > warn ? GateStatus.WARN : GateStatus.PASS);
        return new AuditCheck(name, value, warn, fail, status, msg);
    }

    private static AuditCheck checkLowerIsBad(
            String name, double value, double warn, double fail, String msg) {
        GateStatus status = value < fail ? GateStatus.FAIL : (value < warn ? GateStatus.WARN : GateStatus.PASS);
        return new AuditCheck(name, value, warn, fail, status, msg);
    }
}
