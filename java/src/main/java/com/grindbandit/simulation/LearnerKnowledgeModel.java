package com.grindbandit.simulation;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;

/**
 * Educational knowledge-tracing models: Bayesian Knowledge Tracing (BKT)
 * and 1PL/2PL/3PL Item Response Theory (IRT) logistic recall models.
 */
public final class LearnerKnowledgeModel {

    public record BktParams(double pInit, double pLearn, double pGuess, double pSlip) {
        public BktParams {
            MathGuards.requireProbability(pInit, "pInit");
            MathGuards.requireProbability(pLearn, "pLearn");
            MathGuards.requireProbability(pGuess, "pGuess");
            MathGuards.requireProbability(pSlip, "pSlip");
        }
    }

    private LearnerKnowledgeModel() {
    }

    public static double bktPredictCorrect(double pKnown, BktParams params) {
        MathGuards.requireProbability(pKnown, "pKnown");
        return pKnown * (1.0 - params.pSlip()) + (1.0 - pKnown) * params.pGuess();
    }

    public static double bktUpdatePosterior(double pKnown, boolean correct, BktParams params) {
        MathGuards.requireProbability(pKnown, "pKnown");
        double pObs;
        if (correct) {
            double num = pKnown * (1.0 - params.pSlip());
            double den = num + (1.0 - pKnown) * params.pGuess();
            pObs = den <= 1e-12 ? pKnown : num / den;
        } else {
            double num = pKnown * params.pSlip();
            double den = num + (1.0 - pKnown) * (1.0 - params.pGuess());
            pObs = den <= 1e-12 ? pKnown : num / den;
        }
        return MathGuards.clamp(pObs + (1.0 - pObs) * params.pLearn(), 0.0, 1.0);
    }

    public static double irt1Pl(double abilityTheta, double difficultyB) {
        return irt3Pl(abilityTheta, difficultyB, 1.0, 0.0);
    }

    public static double irt2Pl(double abilityTheta, double difficultyB, double discriminationA) {
        return irt3Pl(abilityTheta, difficultyB, discriminationA, 0.0);
    }

    public static double irt3Pl(double abilityTheta, double difficultyB, double discriminationA, double guessingC) {
        MathGuards.requireFinite(abilityTheta, "abilityTheta");
        MathGuards.requireFinite(difficultyB, "difficultyB");
        MathGuards.requirePositive(discriminationA, "discriminationA");
        MathGuards.requireProbability(guessingC, "guessingC");
        double p = SpecialFunctions.sigmoid(discriminationA * (abilityTheta - difficultyB));
        return guessingC + (1.0 - guessingC) * p;
    }

    /**
     * Fisher information of a 2PL item for computerized adaptive testing (CAT).
     */
    public static double fisherInformation2Pl(double abilityTheta, double difficultyB, double discriminationA) {
        double p = irt2Pl(abilityTheta, difficultyB, discriminationA);
        return discriminationA * discriminationA * p * (1.0 - p);
    }
}
