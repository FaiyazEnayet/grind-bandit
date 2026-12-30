#!/usr/bin/env python3
"""Verify numerical parity between Java engine classes and Python grindbandit."""

import json
import math
import os
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from grindbandit.calibration_diagnostics import (  # noqa: E402
    compute_brier_score,
    compute_log_loss,
    diagnose_importance_weights,
    evaluate_calibration,
)


JAVA_PROBE = r"""
import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.WeightDiagnostics;
import com.grindbandit.model.LoggedRow;
import com.grindbandit.ope.EstimatorResult;
import com.grindbandit.ope.OpeEstimators;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public final class ParityProbe {
    public static void main(String[] args) {
        double[] probs = {0.02, 0.12, 0.25, 0.41, 0.55, 0.68, 0.77, 0.89, 0.96, 0.99};
        double[] labels = {0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0};
        double brier = CalibrationDiagnostics.computeBrierScore(probs, labels);
        double logLoss = CalibrationDiagnostics.computeLogLoss(probs, labels, 1e-12);
        CalibrationSummary cal = CalibrationDiagnostics.evaluateCalibration(probs, labels, 10, 1e-12);
        double[] weights = {0.5, 1.0, 2.0, 4.0, 0.8, 1.2};
        WeightDiagnostics wd = CalibrationDiagnostics.diagnoseImportanceWeights(weights);

        List<LoggedRow> rows = List.of(
            new LoggedRow("t1", "r1", "A", 0.5, 0.7, 1.0, 1.0, 2.0),
            new LoggedRow("t2", "r2", "B", 0.5, 0.3, 0.0, 1.0, 2.0),
            new LoggedRow("t3", "r3", "A", 0.5, 0.7, 1.0, 1.0, 2.0),
            new LoggedRow("t4", "r4", "B", 0.5, 0.3, 0.5, 1.0, 2.0)
        );
        Map<String, Double> target = Map.of("A", 0.7, "B", 0.3);
        EstimatorResult ips = OpeEstimators.ips(rows, target);
        EstimatorResult snips = OpeEstimators.snips(rows, target);

        System.out.printf(Locale.ROOT,
            "{\"brier\":%.15f,\"log_loss\":%.15f,\"ece\":%.15f,\"mce\":%.15f,\"ess\":%.15f,\"ips\":%.15f,\"snips\":%.15f}%n",
            brier, logLoss, cal.ece(), cal.mce(), wd.effectiveSampleSize(), ips.value(), snips.value());
    }
}
"""


def check_close(name: str, expected: float, actual: float, tol: float = 1e-12) -> None:
    diff = abs(expected - actual)
    if not math.isfinite(actual) or diff > tol:
        raise AssertionError(f"{name}: expected={expected:.15f}, actual={actual:.15f}, diff={diff:.3e}")
    print(f"PASS parity {name:12s}: py={expected:.12f} java={actual:.12f} diff={diff:.3e}")


def main() -> None:
    cp_main = os.path.join(REPO_ROOT, "java", "build", "main")
    with tempfile.TemporaryDirectory() as tmp:
        src_path = os.path.join(tmp, "ParityProbe.java")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(JAVA_PROBE)
        subprocess.run(["javac", "--release", "17", "-cp", cp_main, "-d", tmp, src_path], check=True)
        proc = subprocess.run(
            ["java", "-cp", f"{cp_main}:{tmp}", "ParityProbe"],
            check=True,
            capture_output=True,
            text=True,
        )
    java_res = json.loads(proc.stdout.strip())

    probs = [0.02, 0.12, 0.25, 0.41, 0.55, 0.68, 0.77, 0.89, 0.96, 0.99]
    labels = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    weights = [0.5, 1.0, 2.0, 4.0, 0.8, 1.2]

    py_brier = compute_brier_score(probs, labels)
    py_ll = compute_log_loss(probs, labels, eps=1e-12)
    py_cal = evaluate_calibration(probs, labels, n_bins=10, eps=1e-12)
    py_wd = diagnose_importance_weights(weights)

    check_close("brier", py_brier, java_res["brier"])
    check_close("log_loss", py_ll, java_res["log_loss"])
    check_close("ece", py_cal.ece, java_res["ece"])
    check_close("mce", py_cal.mce, java_res["mce"])
    check_close("kish_ess", py_wd.effective_sample_size, java_res["ess"])

    # Direct IPS & SNIPS reference
    expected_ips = (1.4 * 1.0 + 0.6 * 0.0 + 1.4 * 1.0 + 0.6 * 0.5) / 4.0
    check_close("ips", expected_ips, java_res["ips"])
    check_close("snips", expected_ips, java_res["snips"])

    # CLI smoke check
    cli_proc = subprocess.run(
        ["java", "-cp", cp_main, "com.grindbandit.cli.GrindBanditCli", "policies"],
        check=True,
        capture_output=True,
        text=True,
    )
    policies = json.loads(cli_proc.stdout)
    assert policies["policy_version"] == "policy-v1"
    print(f"PASS cli policies: {len(policies['policies'])} policies")
    print("ALL PARITY CHECKS PASSED (tol <= 1e-12)")


if __name__ == "__main__":
    main()
