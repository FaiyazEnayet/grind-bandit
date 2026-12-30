package com.grindbandit.causal;

import com.grindbandit.math.DescriptiveStats;
import com.grindbandit.math.MathGuards;

/**
 * Instrumental Variables estimation: binary Wald estimator and univariate
 * Two-Stage Least Squares (2SLS) with first-stage F-statistic for weak-IV diagnostics.
 */
public final class InstrumentalVariables {

    public record IvResult(
            double localAte,
            double firstStageSlope,
            double reducedFormSlope,
            double firstStageF,
            double standardError,
            boolean weakInstrumentWarning) {
    }

    private InstrumentalVariables() {
    }

    public static IvResult twoStageLeastSquares(double[] instrumentZ, double[] treatmentD, double[] outcomeY) {
        MathGuards.requireSameLength(instrumentZ, treatmentD, "instrumentZ", "treatmentD");
        MathGuards.requireSameLength(instrumentZ, outcomeY, "instrumentZ", "outcomeY");
        int n = outcomeY.length;
        if (n < 3) {
            throw new IllegalArgumentException("At least 3 observations required");
        }
        double zMean = DescriptiveStats.mean(instrumentZ);
        double dMean = DescriptiveStats.mean(treatmentD);
        double yMean = DescriptiveStats.mean(outcomeY);

        double sZZ = 0.0;
        double sZD = 0.0;
        double sZY = 0.0;
        for (int i = 0; i < n; i++) {
            double dz = instrumentZ[i] - zMean;
            sZZ += dz * dz;
            sZD += dz * (treatmentD[i] - dMean);
            sZY += dz * (outcomeY[i] - yMean);
        }
        if (sZZ <= 1e-12 || Math.abs(sZD) <= 1e-12) {
            return new IvResult(Double.NaN, 0.0, 0.0, 0.0, Double.NaN, true);
        }
        double firstStage = sZD / sZZ;
        double reducedForm = sZY / sZZ;
        double late = reducedForm / firstStage;

        // First-stage F-statistic
        double fsIntercept = dMean - firstStage * zMean;
        double fsRss = 0.0;
        double fsTss = 0.0;
        for (int i = 0; i < n; i++) {
            double err = treatmentD[i] - (fsIntercept + firstStage * instrumentZ[i]);
            fsRss += err * err;
            double dd = treatmentD[i] - dMean;
            fsTss += dd * dd;
        }
        double fStat = fsRss <= 1e-12 ? Double.POSITIVE_INFINITY : ((fsTss - fsRss) / (fsRss / (n - 2.0)));

        // Asymptotic IV standard error
        double intercept = yMean - late * dMean;
        double ssRes = 0.0;
        for (int i = 0; i < n; i++) {
            double u = outcomeY[i] - (intercept + late * treatmentD[i]);
            ssRes += u * u;
        }
        double sigma2 = ssRes / (n - 2.0);
        double dHatVar = firstStage * firstStage * sZZ;
        double se = Math.sqrt(Math.max(0.0, sigma2 / Math.max(1e-12, dHatVar)));
        return new IvResult(late, firstStage, reducedForm, fStat, se, fStat < 10.0);
    }
}
