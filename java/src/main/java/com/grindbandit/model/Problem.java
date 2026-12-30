package com.grindbandit.model;

import com.grindbandit.math.MathGuards;
import java.util.List;
import java.util.Objects;

/**
 * Immutable practice problem descriptor matching the repository's problem schema.
 */
public final class Problem implements Comparable<Problem> {

    private final int id;
    private final String title;
    private final Difficulty difficulty;
    private final List<String> topics;
    private final String family;

    public Problem(int id, String title, Difficulty difficulty, List<String> topics, String family) {
        if (id < 0) {
            throw new IllegalArgumentException("problem id must be non-negative, got " + id);
        }
        this.id = id;
        this.title = MathGuards.requireNonBlank(title, "title");
        this.difficulty = MathGuards.requireNonNull(difficulty, "difficulty");
        MathGuards.requireNonEmpty(topics, "topics");
        this.topics = List.copyOf(topics);
        this.family = family == null ? "general" : family;
    }

    public Problem(int id, String title, Difficulty difficulty, List<String> topics) {
        this(id, title, difficulty, topics, "general");
    }

    public int id() {
        return id;
    }

    public String title() {
        return title;
    }

    public Difficulty difficulty() {
        return difficulty;
    }

    public List<String> topics() {
        return topics;
    }

    public String family() {
        return family;
    }

    public boolean hasTopic(String topic) {
        return topics.contains(topic);
    }

    @Override
    public int compareTo(Problem other) {
        return Integer.compare(this.id, other.id);
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof Problem that)) {
            return false;
        }
        return id == that.id
                && title.equals(that.title)
                && difficulty == that.difficulty
                && topics.equals(that.topics)
                && family.equals(that.family);
    }

    @Override
    public int hashCode() {
        return Objects.hash(id, title, difficulty, topics, family);
    }

    @Override
    public String toString() {
        return "Problem{id=" + id + ", title='" + title + "', difficulty=" + difficulty.label()
                + ", topics=" + topics + "}";
    }
}
