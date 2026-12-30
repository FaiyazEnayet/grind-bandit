package com.grindbandit.data;

import com.grindbandit.math.DeterministicRng;
import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Deterministic Algorithm-R reservoir sampler for bounded-memory uniform
 * sampling over streaming bandit logs.
 */
public final class ReservoirSampler<T> {

    private final int capacity;
    private final DeterministicRng rng;
    private final List<T> reservoir;
    private long seen;

    public ReservoirSampler(int capacity, long seed) {
        this.capacity = MathGuards.requirePositiveInt(capacity, "capacity");
        this.rng = new DeterministicRng(seed);
        this.reservoir = new ArrayList<>(capacity);
    }

    public void offer(T item) {
        seen++;
        if (reservoir.size() < capacity) {
            reservoir.add(item);
        } else {
            long j = (long) (rng.nextDouble() * seen);
            if (j < capacity) {
                reservoir.set((int) j, item);
            }
        }
    }

    public void offerAll(Iterable<T> items) {
        for (T item : items) {
            offer(item);
        }
    }

    public List<T> sample() {
        return Collections.unmodifiableList(new ArrayList<>(reservoir));
    }

    public long seenCount() {
        return seen;
    }

    public int capacity() {
        return capacity;
    }

    public int currentSize() {
        return reservoir.size();
    }
}
