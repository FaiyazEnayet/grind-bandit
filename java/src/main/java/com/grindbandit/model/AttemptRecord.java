package com.grindbandit.model;

import com.grindbandit.math.MathGuards;
import java.util.List;

/**
 * Immutable record of a single practice attempt appended to the learner log.
 */
public record AttemptRecord(
        String attemptId,
        int problemId,
        Difficulty difficulty,
        List<String> topics,
        boolean solved,
        double timestampSeconds,
        Double minutes,
        String recommendationId) {

    public AttemptRecord {
        MathGuards.requireNonBlank(attemptId, "attemptId");
        if (problemId < 0) {
            throw new IllegalArgumentException("problemId must be non-negative, got " + problemId);
        }
        MathGuards.requireNonNull(difficulty, "difficulty");
        MathGuards.requireNonEmpty(topics, "topics");
        topics = List.copyOf(topics);
        MathGuards.requireFinite(timestampSeconds, "timestampSeconds");
        if (minutes != null) {
            MathGuards.requirePositive(minutes, "minutes");
        }
    }

    public AttemptRecord(
            String attemptId,
            int problemId,
            Difficulty difficulty,
            List<String> topics,
            boolean solved,
            double timestampSeconds) {
        this(attemptId, problemId, difficulty, topics, solved, timestampSeconds, null, null);
    }
}
