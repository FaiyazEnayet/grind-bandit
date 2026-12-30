package com.grindbandit.model;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Full learner state aggregating per-topic Beta-Bernoulli states, per-problem
 * review history, the Gaussian linear bandit posterior, the append-only attempt
 * log, and validated timing configuration.
 */
public final class BanditState {

    public static final double DEFAULT_HALF_LIFE_DAYS = 30.0;
    public static final double DEFAULT_REVIEW_INTERVAL_DAYS = 7.0;

    private final Map<String, TopicState> topics;
    private final Map<Integer, ProblemState> problems;
    private final List<AttemptRecord> log;
    private BanditPosterior posterior;
    private double halfLifeDays;
    private double reviewIntervalDays;

    public BanditState() {
        this(DEFAULT_HALF_LIFE_DAYS, DEFAULT_REVIEW_INTERVAL_DAYS);
    }

    public BanditState(double halfLifeDays, double reviewIntervalDays) {
        this.halfLifeDays = MathGuards.requirePositive(halfLifeDays, "halfLifeDays");
        this.reviewIntervalDays = MathGuards.requirePositive(reviewIntervalDays, "reviewIntervalDays");
        this.topics = new LinkedHashMap<>();
        this.problems = new LinkedHashMap<>();
        this.log = new ArrayList<>();
        this.posterior = new BanditPosterior();
    }

    public double halfLifeDays() {
        return halfLifeDays;
    }

    public void setHalfLifeDays(double halfLifeDays) {
        this.halfLifeDays = MathGuards.requirePositive(halfLifeDays, "halfLifeDays");
    }

    public double reviewIntervalDays() {
        return reviewIntervalDays;
    }

    public void setReviewIntervalDays(double reviewIntervalDays) {
        this.reviewIntervalDays = MathGuards.requirePositive(reviewIntervalDays, "reviewIntervalDays");
    }

    public TopicState topic(String name) {
        MathGuards.requireNonBlank(name, "topic name");
        return topics.computeIfAbsent(name, k -> new TopicState());
    }

    public TopicState getTopicIfPresent(String name) {
        return topics.get(name);
    }

    public Map<String, TopicState> topics() {
        return Collections.unmodifiableMap(topics);
    }

    public ProblemState problem(int problemId) {
        if (problemId < 0) {
            throw new IllegalArgumentException("problemId must be non-negative");
        }
        return problems.computeIfAbsent(problemId, k -> new ProblemState());
    }

    public ProblemState getProblemIfPresent(int problemId) {
        return problems.get(problemId);
    }

    public Map<Integer, ProblemState> problems() {
        return Collections.unmodifiableMap(problems);
    }

    public List<AttemptRecord> log() {
        return Collections.unmodifiableList(log);
    }

    public void appendLog(AttemptRecord record) {
        MathGuards.requireNonNull(record, "record");
        log.add(record);
    }

    public BanditPosterior posterior() {
        return posterior;
    }

    public void setPosterior(BanditPosterior posterior) {
        this.posterior = MathGuards.requireNonNull(posterior, "posterior");
    }

    public BanditState copy() {
        BanditState clone = new BanditState(halfLifeDays, reviewIntervalDays);
        for (Map.Entry<String, TopicState> e : topics.entrySet()) {
            clone.topics.put(e.getKey(), e.getValue().copy());
        }
        for (Map.Entry<Integer, ProblemState> e : problems.entrySet()) {
            clone.problems.put(e.getKey(), e.getValue().copy());
        }
        clone.log.addAll(log);
        clone.posterior = posterior.copy();
        return clone;
    }
}
