package com.grindbandit.simulation;

/**
 * Item Response Theory (IRT 1PL/2PL) difficulty calibration simulator for
 * adaptive drill selection and mastery probability estimation.
 */
public final class DifficultyCalibrationSim {

    private DifficultyCalibrationSim() {}

    public static double probabilityCorrect2Pl(double ability, double difficulty, double discrimination) {
        double z = discrimination * (ability - difficulty);
        return sigmoid(z);
    }

    public static double probabilityCorrect3Pl(
            double ability, double difficulty, double discrimination, double guessing) {
        double g = Math.max(0.0, Math.min(0.5, guessing));
        return g + (1.0 - g) * probabilityCorrect2Pl(ability, difficulty, discrimination);
    }

    public static double fisherInformation2Pl(double ability, double difficulty, double discrimination) {
        double p = probabilityCorrect2Pl(ability, difficulty, discrimination);
        return discrimination * discrimination * p * (1.0 - p);
    }

    public static double updateAbilityEapStep(
            double currentAbility, double difficulty, double discrimination, boolean correct, double stepSize) {
        double p = probabilityCorrect2Pl(currentAbility, difficulty, discrimination);
        double obs = correct ? 1.0 : 0.0;
        double grad = discrimination * (obs - p) - 0.1 * currentAbility;
        return currentAbility + stepSize * grad;
    }

    private static double sigmoid(double x) {
        if (x >= 0.0) {
            double e = Math.exp(-x);
            return 1.0 / (1.0 + e);
        }
        double e = Math.exp(x);
        return e / (1.0 + e);
    }
}
