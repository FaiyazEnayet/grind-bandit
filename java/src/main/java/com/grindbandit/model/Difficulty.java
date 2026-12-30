package com.grindbandit.model;

/**
 * Problem difficulty tiers with numeric encoding and predeclared duration priors
 * matching {@code bandit.DIFFICULTY_NUM} and {@code time_aware.DIFFICULTY_PRIOR_MINUTES}.
 */
public enum Difficulty {
    EASY("Easy", 0.0, 15.0),
    MEDIUM("Medium", 0.5, 30.0),
    HARD("Hard", 1.0, 45.0);

    private final String label;
    private final double numericValue;
    private final double priorMinutes;

    Difficulty(String label, double numericValue, double priorMinutes) {
        this.label = label;
        this.numericValue = numericValue;
        this.priorMinutes = priorMinutes;
    }

    public String label() {
        return label;
    }

    public double numericValue() {
        return numericValue;
    }

    public double priorMinutes() {
        return priorMinutes;
    }

    public static Difficulty fromLabel(String label) {
        if (label == null) {
            throw new IllegalArgumentException("difficulty label must not be null");
        }
        return switch (label) {
            case "Easy", "easy", "EASY" -> EASY;
            case "Medium", "medium", "MEDIUM" -> MEDIUM;
            case "Hard", "hard", "HARD" -> HARD;
            default -> throw new IllegalArgumentException("Unknown difficulty label: " + label);
        };
    }

    /**
     * Difficulty level implied by current weakest-topic mastery, on the 0 / 0.5 / 1 scale,
     * matching {@code bandit.target_difficulty}.
     */
    public static double targetDifficulty(double mastery) {
        if (mastery < 0.4) {
            return 0.0;
        }
        if (mastery < 0.7) {
            return 0.5;
        }
        return 1.0;
    }
}
