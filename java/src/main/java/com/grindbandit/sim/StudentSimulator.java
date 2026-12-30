package com.grindbandit.sim;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import com.grindbandit.math.SpecialFunctions;
import com.grindbandit.model.Problem;
import java.util.List;

/**
 * Item-response-theory (IRT) learner simulator with forgetting, learning gain
 * upon attempts, slip/guess rates, and realistic difficulty-dependent durations.
 */
public final class StudentSimulator implements BanditEnvironment {

    private final LearnerProfile profile;
    private final double difficultyWeight;
    private final double skillScale;

    public StudentSimulator(LearnerProfile profile) {
        this(profile, 2.2, 1.35);
    }

    public StudentSimulator(LearnerProfile profile, double difficultyWeight, double skillScale) {
        this.profile = MathGuards.requireNonNull(profile, "profile");
        this.difficultyWeight = MathGuards.requirePositive(difficultyWeight, "difficultyWeight");
        this.skillScale = MathGuards.requirePositive(skillScale, "skillScale");
    }

    public LearnerProfile profile() {
        return profile;
    }

    private double meanSkill(Problem problem) {
        double sum = 0.0;
        for (String t : problem.topics()) {
            sum += profile.skill(t);
        }
        return sum / problem.topics().size();
    }

    @Override
    public double solveProbability(Problem problem) {
        double diff = (problem.difficulty().numericValue() - 0.5) * difficultyWeight;
        double raw = SpecialFunctions.sigmoid(skillScale * meanSkill(problem) - diff);
        double guess = profile.guessProbability();
        double slip = profile.slipProbability();
        return MathGuards.clamp(guess + (1.0 - guess - slip) * raw, 0.01, 0.99);
    }

    /**
     * Expected learning reward peaks in the zone of proximal development
     * (moderate solve probability around 0.55-0.70) rather than trivial items.
     */
    @Override
    public double expectedReward(Problem problem) {
        double pSolve = solveProbability(problem);
        double zpd = 1.0 - Math.abs(pSolve - 0.60) * 1.4;
        double noveltyBonus = 0.15;
        return MathGuards.clamp(0.45 * zpd + 0.40 * pSolve + noveltyBonus - 0.15, -1.0, 1.0);
    }

    @Override
    public StepOutcome step(Problem problem, double elapsedDays, long seed) {
        profile.decayTowardBaseline(elapsedDays, 0.0);
        DeterministicRng rng = new DeterministicRng(seed);
        double pSolve = solveProbability(problem);
        double expected = expectedReward(problem);
        boolean solved = rng.nextBernoulli(pSolve);

        double baseReward = solved ? (0.45 + 0.35 * (1.0 - pSolve)) : (-0.25 + 0.15 * pSolve);
        double noise = rng.nextNormal(0.0, 0.08);
        double reward = MathGuards.clamp(baseReward + noise, -1.0, 1.0);

        double durationMean = problem.difficulty().priorMinutes() * (solved ? 0.9 : 1.25);
        double duration = Math.max(4.0, rng.nextNormal(durationMean, durationMean * 0.22));

        double gain = solved ? profile.learningRate() : profile.learningRate() * 0.35;
        for (String t : problem.topics()) {
            profile.boostSkill(t, gain);
        }
        return new StepOutcome(solved, reward, expected, duration, 0.0);
    }

    @Override
    public double oracleBestReward(List<Problem> candidates) {
        double best = Double.NEGATIVE_INFINITY;
        for (Problem p : candidates) {
            best = Math.max(best, expectedReward(p));
        }
        return best;
    }

    public double averageTrueSkill() {
        double sum = 0.0;
        for (double v : profile.trueSkills().values()) {
            sum += v;
        }
        return profile.trueSkills().isEmpty() ? 0.0 : sum / profile.trueSkills().size();
    }
}
