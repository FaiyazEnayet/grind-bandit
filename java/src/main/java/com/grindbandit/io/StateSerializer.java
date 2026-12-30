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

    @SuppressWarnings("unchecked")
    public static BanditState fromJson(String json) {
        Map<String, Object> root = JsonParser.parseObject(json);
        double halfLife = BanditState.DEFAULT_HALF_LIFE_DAYS;
        double reviewInterval = BanditState.DEFAULT_REVIEW_INTERVAL_DAYS;
        if (root.get("config") instanceof Map<?, ?> cfg) {
            if (cfg.get("half_life_days") instanceof Number n) {
                halfLife = n.doubleValue();
            }
            if (cfg.get("review_interval_days") instanceof Number n) {
                reviewInterval = n.doubleValue();
            }
        }
        BanditState state = new BanditState(halfLife, reviewInterval);

        if (root.get("topics") instanceof Map<?, ?> topics) {
            for (Map.Entry<?, ?> e : topics.entrySet()) {
                Map<String, Object> tm = (Map<String, Object>) e.getValue();
                TopicState ts = new TopicState(
                        JsonParser.asDouble(tm.get("alpha"), "alpha"),
                        JsonParser.asDouble(tm.get("beta"), "beta"),
                        JsonParser.asInt(tm.get("attempts"), "attempts"),
                        JsonParser.asInt(tm.get("solved"), "solved"),
                        tm.get("last_ts") == null ? null : JsonParser.asDouble(tm.get("last_ts"), "last_ts"));
                TopicState target = state.topic(String.valueOf(e.getKey()));
                target.setAlpha(ts.alpha());
                target.setBeta(ts.beta());
                // Sync fields cleanly via direct reconstruction helper.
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

        if (root.get("problems") instanceof Map<?, ?> problems) {
            for (Map.Entry<?, ?> e : problems.entrySet()) {
                int pid = Integer.parseInt(String.valueOf(e.getKey()));
                Map<String, Object> pm = (Map<String, Object>) e.getValue();
                int attempts = JsonParser.asInt(pm.get("attempts"), "attempts");
                int solved = JsonParser.asInt(pm.get("solved"), "solved");
                Double lastTs = pm.get("last_ts") == null ? null : JsonParser.asDouble(pm.get("last_ts"), "last_ts");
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

        if (root.get("bandit") instanceof Map<?, ?> bandit) {
            double[] mean = JsonParser.asDoubleArray(bandit.get("mean"), "bandit.mean");
            List<Object> rawPrec = (List<Object>) bandit.get("prec");
            double[][] prec = new double[rawPrec.size()][];
            for (int i = 0; i < rawPrec.size(); i++) {
                prec[i] = JsonParser.asDoubleArray(rawPrec.get(i), "bandit.prec[" + i + "]");
            }
            state.setPosterior(new BanditPosterior(mean, prec));
        }

        if (root.get("log") instanceof List<?> logList) {
            for (Object item : logList) {
                Map<String, Object> am = (Map<String, Object>) item;
                List<String> topics = new ArrayList<>();
                for (Object t : (List<Object>) am.get("topics")) {
                    topics.add(String.valueOf(t));
                }
                state.appendLog(new AttemptRecord(
                        JsonParser.asString(am.get("attempt_id"), "attempt_id"),
                        JsonParser.asInt(am.get("problem_id"), "problem_id"),
                        Difficulty.fromLabel(JsonParser.asString(am.get("difficulty"), "difficulty")),
                        topics,
                        Boolean.TRUE.equals(am.get("solved")),
                        JsonParser.asDouble(am.get("ts"), "ts"),
                        am.get("minutes") == null ? null : JsonParser.asDouble(am.get("minutes"), "minutes"),
                        am.get("recommendation_id") == null
                                ? null
                                : String.valueOf(am.get("recommendation_id"))));
            }
        }
        return state;
    }
}
