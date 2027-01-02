package com.grindbandit;

import com.grindbandit.io.StateSerializer;
import com.grindbandit.model.AttemptRecord;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Difficulty;
import java.util.List;

/**
 * Hardening tests ensuring {@link StateSerializer#fromJson(String)} rejects
 * corrupted, truncated, jagged, and non-finite state payloads cleanly.
 */
public final class StateSerializerHardeningTest {

    private StateSerializerHardeningTest() {
    }

    public static void runAll() {
        testRoundTripPreservesState();
        testRejectsBlankAndTruncatedJson();
        testRejectsInvalidConfig();
        testRejectsMalformedTopicsAndProblems();
        testRejectsMalformedPosteriorMatrices();
        testRejectsMalformedLogEntries();
    }

    private static void testRoundTripPreservesState() {
        BanditState state = new BanditState(21.0, 5.0);
        state.topic("dp").recordAttempt(true, 1000.0);
        state.problem(42).recordAttempt(true, 1000.0);
        state.appendLog(new AttemptRecord(
                "att-1", 42, Difficulty.MEDIUM, List.of("dp"), true, 1000.0, 15.0, "rec-1"));

        String json = StateSerializer.toJson(state, false);
        BanditState restored = StateSerializer.fromJson(json);

        TestAssert.assertNear(21.0, restored.halfLifeDays(), 1e-12, "round-trip halfLifeDays");
        TestAssert.assertNear(5.0, restored.reviewIntervalDays(), 1e-12, "round-trip reviewIntervalDays");
        TestAssert.assertEquals(1, restored.topic("dp").attempts(), "round-trip topic attempts");
        TestAssert.assertEquals(1, restored.problem(42).attempts(), "round-trip problem attempts");
        TestAssert.assertEquals(1, restored.log().size(), "round-trip log size");
    }

    private static void testRejectsBlankAndTruncatedJson() {
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(null), "null state json");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson("   "), "blank state json");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson("{\"config\": {\"half_life_days\": 30"),
                "truncated state json");
    }

    private static void testRejectsInvalidConfig() {
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson("{\"config\": \"bad\"}"),
                "non-object config");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson("{\"config\": {\"half_life_days\": 0}}"),
                "zero half_life_days");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson("{\"config\": {\"review_interval_days\": -2}}"),
                "negative review_interval_days");
    }

    private static void testRejectsMalformedTopicsAndProblems() {
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"topics\": {\"dp\": {\"alpha\": 1, \"beta\": 1, \"attempts\": 1, \"solved\": 2}}}"),
                "solved exceeds attempts in topic");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"topics\": {\"dp\": {\"alpha\": -1, \"beta\": 1, \"attempts\": 0, \"solved\": 0}}}"),
                "negative alpha in topic");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"problems\": {\"not-an-int\": {\"attempts\": 1, \"solved\": 1}}}"),
                "non-integer problem id key");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"problems\": {\"7\": {\"attempts\": -1, \"solved\": 0}}}"),
                "negative problem attempts");
    }

    private static void testRejectsMalformedPosteriorMatrices() {
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"bandit\": {\"mean\": [], \"prec\": []}}"),
                "empty bandit mean");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"bandit\": {\"mean\": [0, 0], \"prec\": \"bad\"}}"),
                "non-array bandit prec");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"bandit\": {\"mean\": [0, 0], \"prec\": [[1, 0]]}}"),
                "bandit prec row count mismatch");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"bandit\": {\"mean\": [0, 0], \"prec\": [[1, 0], [0]]}}"),
                "jagged bandit prec row");
    }

    private static void testRejectsMalformedLogEntries() {
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson("{\"log\": {}}"),
                "non-array log field");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"log\": [{\"attempt_id\": \"a\", \"problem_id\": 1, \"difficulty\": \"easy\", "
                                + "\"topics\": \"not-a-list\", \"solved\": true, \"ts\": 10}]}"),
                "non-array log topics");
        TestAssert.assertThrows(IllegalArgumentException.class,
                () -> StateSerializer.fromJson(
                        "{\"log\": [{\"attempt_id\": \"a\", \"problem_id\": 1, \"difficulty\": \"easy\", "
                                + "\"topics\": [\"dp\"], \"solved\": true, \"ts\": 10, \"minutes\": -5}]}"),
                "negative log minutes");
    }
}
