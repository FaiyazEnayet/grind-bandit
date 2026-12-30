package com.grindbandit.ope.advanced;

/**
 * Audits logged propensity scores against empirical action selection rates
 * to verify logging instrumentation integrity prior to OPE.
 */
public final class PropensityCalibrationAudit {

    public static final class ArmAudit {
        public final int arm;
        public final double predictedMeanProb;
        public final double empiricalRate;
        public final double absoluteGap;
        public final double zScore;

        public ArmAudit(int arm, double predictedMeanProb, double empiricalRate, double zScore) {
            this.arm = arm;
            this.predictedMeanProb = predictedMeanProb;
            this.empiricalRate = empiricalRate;
            this.absoluteGap = Math.abs(predictedMeanProb - empiricalRate);
            this.zScore = zScore;
        }
    }

    private PropensityCalibrationAudit() {}

    public static ArmAudit[] audit(int[] chosenArms, double[][] loggedProbs) {
        int n = chosenArms.length;
        int k = loggedProbs[0].length;
        double[] sumP = new double[k];
        double[] varP = new double[k];
        int[] chosen = new int[k];

        for (int i = 0; i < n; i++) {
            chosen[chosenArms[i]]++;
            for (int a = 0; a < k; a++) {
                double p = loggedProbs[i][a];
                sumP[a] += p;
                varP[a] += p * (1.0 - p);
            }
        }
        ArmAudit[] out = new ArmAudit[k];
        for (int a = 0; a < k; a++) {
            double predMean = n > 0 ? sumP[a] / n : 0.0;
            double empRate = n > 0 ? (double) chosen[a] / n : 0.0;
            double se = n > 0 ? Math.sqrt(Math.max(1e-12, varP[a])) / n : 1.0;
            double z = (empRate - predMean) / se;
            out[a] = new ArmAudit(a, predMean, empRate, z);
        }
        return out;
    }
}
