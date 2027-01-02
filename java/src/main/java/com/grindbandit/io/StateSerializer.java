package com.grindbandit.io;

import com.grindbandit.model.AttemptRecord;
import com.grindbandit.model.BanditPosterior;
import com.grindbandit.model.BanditState;
import com.grindbandit.model.Difficulty;
import com.grindbandit.model.ProblemState;
import com.grindbandit.model.TopicState;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Deterministic JSON serialization and deserialization for full
 * {@link BanditState} snapshots, preserving posteriors, Beta-Bernoulli counts,
 * review history, configuration, and append-only attempt logs.
 */
public final class StateSerializer {

    private StateSerializer() {
    }

    public static String toJson(BanditState state, boolean pretty) {
        Map<String, Object> root = new LinkedHashMap<>();
        Map<String, Object> config = new LinkedHashMap<>();
        config.put("half_life_days", state.halfLifeDays());
        config.put("review_interval_days", state.reviewIntervalDays());
        root.put("config", config);

        Map<String, Object> topics = new LinkedHashMap<>();
        for (Map.Entry<String, TopicState> e : state.topics().entrySet()) {
            TopicState t = e.getValue();
            Map<String, Object> tm = new LinkedHashMap<>();
            tm.put("alpha", t.alpha());
            tm.put("beta", t.beta());
            tm.put("attempts", t.attempts());
            tm.put("solved", t.solved());
            tm.put("last_ts", t.lastTs());
            topics.put(e.getKey(), tm);
        }
        root.put("topics", topics);

        Map<String, Object> problems = new LinkedHashMap<>();
        for (Map.Entry<Integer, ProblemState> e : state.problems().entrySet()) {
            ProblemState p = e.getValue();
            Map<String, Object> pm = new LinkedHashMap<>();
            pm.put("attempts", p.attempts());
            pm.put("solved", p.solved());
            pm.put("ever_solved", p.everSolved());
            pm.put("last_ts", p.lastTs());
            problems.put(String.valueOf(e.getKey()), pm);
        }
        root.put("problems", problems);

        Map<String, Object> bandit = new LinkedHashMap<>();
        bandit.put("mean", state.posterior().mean());
        double[][] prec = state.posterior().precision();
        List<double[]> precRows = new ArrayList<>(prec.length);
        for (double[] row : prec) {
            precRows.add(row);
        }
        bandit.put("prec", precRows);
        root.put("bandit", bandit);

        List<Map<String, Object>> logList = new ArrayList<>(state.log().size());
        for (AttemptRecord a : state.log()) {
            Map<String, Object> am = new LinkedHashMap<>();
            am.put("attempt_id", a.attemptId());
            am.put("problem_id", a.problemId());
            am.put("difficulty", a.difficulty().label());
            am.put("topics", a.topics());
            am.put("solved", a.solved());
            am.put("ts", a.timestampSeconds());
            am.put("minutes", a.minutes());
            am.put("recommendation_id", a.recommendationId());
            logList.add(am);
        }
        root.put("log", logList);
        return pretty ? JsonWriter.pretty(root) : JsonWriter.stringify(root);
    }

    public static BanditState fromJson(String json) {
        if (json == null || json.isBlank()) {
            throw new IllegalArgumentException("State JSON must not be null or blank");
        }
        Map<String, Object> root = JsonParser.parseObject(json);
        double halfLife = BanditState.DEFAULT_HALF_LIFE_DAYS;
        double reviewInterval = BanditState.DEFAULT_REVIEW_INTERVAL_DAYS;
        if (root.containsKey("config") && root.get("config") != null) {
            Map<String, Object> cfg = asObjectMap(root.get("config"), "config");
            if (cfg.containsKey("half_life_days") && cfg.get("half_life_days") != null) {
                halfLife = requireFinitePositive(
                        JsonParser.asDouble(cfg.get("half_life_days"), "config.half_life_days"),
                        "config.half_life_days");
            }
            if (cfg.containsKey("review_interval_days") && cfg.get("review_interval_days") != null) {
                reviewInterval = requireFinitePositive(
                        JsonParser.asDouble(cfg.get("review_interval_days"), "config.review_interval_days"),
                        "config.review_interval_days");
            }
        }
        BanditState state = new BanditState(halfLife, reviewInterval);

        if (root.containsKey("topics") && root.get("topics") != null) {
            Map<String, Object> topics = asObjectMap(root.get("topics"), "topics");
            for (Map.Entry<String, Object> e : topics.entrySet()) {
                String topicName = e.getKey();
                Map<String, Object> tm = asObjectMap(e.getValue(), "topics." + topicName);
                double alpha = requireFinitePositive(
                        JsonParser.asDouble(tm.get("alpha"), "topics." + topicName + ".alpha"),
                        "topics." + topicName + ".alpha");
                double beta = requireFinitePositive(
                        JsonParser.asDouble(tm.get("beta"), "topics." + topicName + ".beta"),
                        "topics." + topicName + ".beta");
                int attempts = JsonParser.asInt(tm.get("attempts"), "topics." + topicName + ".attempts");
                int solved = JsonParser.asInt(tm.get("solved"), "topics." + topicName + ".solved");
                validateCounts(attempts, solved, "topics." + topicName);
                Double lastTs = tm.get("last_ts") == null
                        ? null
                        : requireFinite(
                                JsonParser.asDouble(tm.get("last_ts"), "topics." + topicName + ".last_ts"),
                                "topics." + topicName + ".last_ts");
                TopicState ts = new TopicState(alpha, beta, attempts, solved, lastTs);
                TopicState target = state.topic(topicName);
                target.setAlpha(ts.alpha());
                target.setBeta(ts.beta());
                if (ts.attempts() > 0 && ts.lastTs() != null) {
                    int remainingSolved = ts.solved();
                    for (int i = 0; i < ts.attempts(); i++) {
                        boolean s = remainingSolved > 0;
                        if (s) {
                            remainingSolved--;
                        }
                        target.recordAttempt(s, ts.lastTs());
                    }
                    target.setAlpha(ts.alpha());
                    target.setBeta(ts.beta());
                }
            }
        }

        if (root.containsKey("problems") && root.get("problems") != null) {
            Map<String, Object> problems = asObjectMap(root.get("problems"), "problems");
            for (Map.Entry<String, Object> e : problems.entrySet()) {
                int pid = parseProblemId(e.getKey());
                Map<String, Object> pm = asObjectMap(e.getValue(), "problems." + e.getKey());
                int attempts = JsonParser.asInt(pm.get("attempts"), "problems." + e.getKey() + ".attempts");
                int solved = JsonParser.asInt(pm.get("solved"), "problems." + e.getKey() + ".solved");
                validateCounts(attempts, solved, "problems." + e.getKey());
                Double lastTs = pm.get("last_ts") == null
                        ? null
                        : requireFinite(
                                JsonParser.asDouble(pm.get("last_ts"), "problems." + e.getKey() + ".last_ts"),
                                "problems." + e.getKey() + ".last_ts");
                ProblemState ps = state.problem(pid);
                if (attempts > 0 && lastTs != null) {
                    int remSolved = solved;
                    for (int i = 0; i < attempts; i++) {
                        boolean s = remSolved > 0;
                        if (s) {
                            remSolved--;
                        }
                        ps.recordAttempt(s, lastTs);
                    }
                }
            }
        }

        if (root.containsKey("bandit") && root.get("bandit") != null) {
            Map<String, Object> bandit = asObjectMap(root.get("bandit"), "bandit");
            double[] mean = JsonParser.asDoubleArray(bandit.get("mean"), "bandit.mean");
            if (mean.length == 0) {
                throw new IllegalArgumentException("bandit.mean must not be empty");
            }
            for (int i = 0; i < mean.length; i++) {
                requireFinite(mean[i], "bandit.mean[" + i + "]");
            }
            Object rawPrecObj = bandit.get("prec");
            if (!(rawPrecObj instanceof List<?> rawPrec)) {
                throw new IllegalArgumentException("Expected array for field 'bandit.prec'");
            }
            if (rawPrec.size() != mean.length) {
                throw new IllegalArgumentException(
                        "bandit.prec row count (" + rawPrec.size()
                                + ") must match bandit.mean length (" + mean.length + ")");
            }
            double[][] prec = new double[rawPrec.size()][];
            for (int i = 0; i < rawPrec.size(); i++) {
                double[] row = JsonParser.asDoubleArray(rawPrec.get(i), "bandit.prec[" + i + "]");
                if (row.length != mean.length) {
                    throw new IllegalArgumentException(
                            "bandit.prec[" + i + "] length (" + row.length
                                    + ") must match bandit.mean length (" + mean.length + ")");
                }
                for (int j = 0; j < row.length; j++) {
                    requireFinite(row[j], "bandit.prec[" + i + "][" + j + "]");
                }
                prec[i] = row;
            }
            state.setPosterior(new BanditPosterior(mean, prec));
        }

        if (root.containsKey("log") && root.get("log") != null) {
            Object rawLog = root.get("log");
            if (!(rawLog instanceof List<?> logList)) {
                throw new IllegalArgumentException("Expected array for field 'log'");
            }
            for (int idx = 0; idx < logList.size(); idx++) {
                Map<String, Object> am = asObjectMap(logList.get(idx), "log[" + idx + "]");
                Object rawTopics = am.get("topics");
                if (!(rawTopics instanceof List<?> topicList)) {
                    throw new IllegalArgumentException("Expected array for field 'log[" + idx + "].topics'");
                }
                List<String> topics = new ArrayList<>(topicList.size());
                for (Object t : topicList) {
                    if (!(t instanceof String s)) {
                        throw new IllegalArgumentException(
                                "Expected string in 'log[" + idx + "].topics'");
                    }
                    topics.add(s);
                }
                double ts = requireFinite(
                        JsonParser.asDouble(am.get("ts"), "log[" + idx + "].ts"),
                        "log[" + idx + "].ts");
                Double minutes = null;
                if (am.get("minutes") != null) {
                    double m = requireFinite(
                            JsonParser.asDouble(am.get("minutes"), "log[" + idx + "].minutes"),
                            "log[" + idx + "].minutes");
                    if (m < 0.0) {
                        throw new IllegalArgumentException("log[" + idx + "].minutes must be non-negative");
                    }
                    minutes = m;
                }
                state.appendLog(new AttemptRecord(
                        JsonParser.asString(am.get("attempt_id"), "attempt_id"),
                        JsonParser.asInt(am.get("problem_id"), "problem_id"),
                        Difficulty.fromLabel(JsonParser.asString(am.get("difficulty"), "difficulty")),
                        topics,
                        Boolean.TRUE.equals(am.get("solved")),
                        ts,
                        minutes,
                        am.get("recommendation_id") == null
                                ? null
                                : String.valueOf(am.get("recommendation_id"))));
            }
        }
        return state;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asObjectMap(Object obj, String field) {
        if (!(obj instanceof Map<?, ?> map)) {
            throw new IllegalArgumentException("Expected object for field '" + field + "'");
        }
        return (Map<String, Object>) map;
    }

    private static int parseProblemId(String key) {
        try {
            return Integer.parseInt(key);
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException("Invalid integer problem ID in 'problems': " + key, ex);
        }
    }

    private static void validateCounts(int attempts, int solved, String field) {
        if (attempts < 0) {
            throw new IllegalArgumentException(field + ".attempts must be non-negative");
        }
        if (solved < 0) {
            throw new IllegalArgumentException(field + ".solved must be non-negative");
        }
        if (solved > attempts) {
            throw new IllegalArgumentException(field + ".solved cannot exceed attempts");
        }
    }

    private static double requireFinite(double value, String field) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException(field + " must be finite");
        }
        return value;
    }

    private static double requireFinitePositive(double value, String field) {
        if (!Double.isFinite(value) || value <= 0.0) {
            throw new IllegalArgumentException(field + " must be finite and positive");
        }
        return value;
    }
}
