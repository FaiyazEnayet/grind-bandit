package com.grindbandit.mastery;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.VectorOps;
import com.grindbandit.model.AttemptRecord;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Problem;
import com.grindbandit.model.RecommendationRecord;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * Verifies auditable recommendation records by reconstructing candidate contexts
 * and verifying argmax winner determinism from recorded theta snapshots.
 */
public final class ReplayEngine {

    public record ReplayCheck(
            String recommendationId,
            boolean matchesWinner,
            int recordedWinnerId,
            int replayedWinnerId,
            double maxContextDiff,
            double maxScoreDiff) {
    }

    private ReplayEngine() {
    }

    public static BanditState rebuildStateUpTo(
            List<AttemptRecord> entries, double uptoTs, double halfLifeDays, double reviewIntervalDays) {
        MathGuards.requireNonNull(entries, "entries");
        MathGuards.requireFinite(uptoTs, "uptoTs");
        BanditState state = new BanditState(halfLifeDays, reviewIntervalDays);
        for (AttemptRecord entry : entries) {
            if (entry.timestampSeconds() <= uptoTs) {
                double reward = MasteryModel.computeMasteryReward(
                        state, entry.topics(), entry.solved(), entry.timestampSeconds());
                MasteryModel.update(state, entry.topics(), entry.solved(), entry.timestampSeconds());
                state.problem(entry.problemId()).recordAttempt(entry.solved(), entry.timestampSeconds());
                state.appendLog(entry);
                // Reconstruct a minimal problem wrapper for context update.
                Problem stub = new Problem(
                        entry.problemId(),
                        "P" + entry.problemId(),
                        entry.difficulty(),
                        entry.topics());
                double[] x = ContextExtractor.extractV2(stub, state, entry.timestampSeconds());
                state.posterior().observe(x, reward);
            }
        }
        return state;
    }

    public static ReplayCheck verifyRecommendation(RecommendationRecord record) {
        MathGuards.requireNonNull(record, "record");
        double[] theta = record.sampledTheta();
        List<RecommendationRecord.CandidateEntry> candidates = record.candidates();
        if (theta == null || candidates == null || candidates.isEmpty()) {
            throw new IllegalArgumentException("Recommendation record lacks theta or candidates");
        }
        int bestId = Integer.MAX_VALUE;
        double bestScore = Double.NEGATIVE_INFINITY;
        double maxScoreDiff = 0.0;
        for (RecommendationRecord.CandidateEntry entry : candidates) {
            double[] ctx = entry.contextCopy();
            double replayedScore = VectorOps.dot(theta, ctx);
            double diff = Math.abs(replayedScore - entry.sampledScore());
            if (diff > maxScoreDiff) {
                maxScoreDiff = diff;
            }
            if (replayedScore > bestScore || (replayedScore == bestScore && entry.problemId() < bestId)) {
                bestScore = replayedScore;
                bestId = entry.problemId();
            }
        }
        return new ReplayCheck(
                record.id(),
                bestId == record.selectedProblemId(),
                record.selectedProblemId(),
                bestId,
                0.0,
                maxScoreDiff);
    }

    public static ReplayCheck verifyAgainstState(
            RecommendationRecord record, List<Problem> candidates, BanditState state) {
        MathGuards.requireNonNull(record, "record");
        MathGuards.requireNonNull(candidates, "candidates");
        MathGuards.requireNonNull(state, "state");
        Map<String, Double> mastery = MasteryModel.masteryMap(state, record.timestampSeconds());
        List<Problem> ordered = candidates.stream()
                .sorted(Comparator.comparingInt(Problem::id))
                .toList();
        double maxContextDiff = 0.0;
        double maxScoreDiff = 0.0;
        double[] theta = record.sampledTheta();
        int bestId = Integer.MAX_VALUE;
        double bestScore = Double.NEGATIVE_INFINITY;

        for (Problem p : ordered) {
            double[] ctx = ContextExtractor.extract(
                    p, state, record.timestampSeconds(), record.featureVersion(), mastery);
            for (RecommendationRecord.CandidateEntry entry : record.candidates()) {
                if (entry.problemId() == p.id()) {
                    double[] logged = entry.contextCopy();
                    for (int i = 0; i < Math.min(ctx.length, logged.length); i++) {
                        maxContextDiff = Math.max(maxContextDiff, Math.abs(ctx[i] - logged[i]));
                    }
                    double s = VectorOps.dot(theta, ctx);
                    maxScoreDiff = Math.max(maxScoreDiff, Math.abs(s - entry.sampledScore()));
                    if (s > bestScore || (s == bestScore && p.id() < bestId)) {
                        bestScore = s;
                        bestId = p.id();
                    }
                    break;
                }
            }
        }
        return new ReplayCheck(
                record.id(),
                bestId == record.selectedProblemId(),
                record.selectedProblemId(),
                bestId,
                maxContextDiff,
                maxScoreDiff);
    }
}
