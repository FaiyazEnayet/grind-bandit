package com.grindbandit.diagnostics;

/**
 * Monitors rolling calibration drift (Brier score and mean predicted probability)
 * against a baseline reference window.
 */
public final class CalibrationDriftMonitor {

    private final double baselineBrier;
    private final double baselineMeanPred;
    private final double brierAlertDelta;
    private final double biasAlertDelta;

    private double brierSum;
    private double predSum;
    private double outcomeSum;
    private long count;

    public CalibrationDriftMonitor(
            double baselineBrier,
            double baselineMeanPred,
            double brierAlertDelta,
            double biasAlertDelta) {
        this.baselineBrier = baselineBrier;
        this.baselineMeanPred = baselineMeanPred;
        this.brierAlertDelta = brierAlertDelta;
        this.biasAlertDelta = biasAlertDelta;
    }

    public void update(double predictedProb, double outcome) {
        double p = Math.max(0.0, Math.min(1.0, predictedProb));
        double err = p - outcome;
        brierSum += err * err;
        predSum += p;
        outcomeSum += outcome;
        count++;
    }

    public double currentBrier() {
        return count > 0 ? brierSum / count : 0.0;
    }

    public double currentBias() {
        return count > 0 ? (predSum - outcomeSum) / count : 0.0;
    }

    public boolean isBrierDrifted() {
        return count > 0 && (currentBrier() - baselineBrier) > brierAlertDelta;
    }

    public boolean isBiasDrifted() {
        return count > 0 && Math.abs((predSum / count) - baselineMeanPred) > biasAlertDelta;
    }

    public long observationCount() {
        return count;
    }

    public void reset() {
        brierSum = 0.0;
        predSum = 0.0;
        outcomeSum = 0.0;
        count = 0L;
    }
}
