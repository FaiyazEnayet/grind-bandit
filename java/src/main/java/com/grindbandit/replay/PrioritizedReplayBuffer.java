package com.grindbandit.replay;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Proportional prioritized experience replay buffer with importance-sampling
 * weight correction for off-policy contextual bandit updates.
 */
public final class PrioritizedReplayBuffer<T> {

    public static final class SampleBatch<T> {
        public final List<T> items;
        public final int[] indices;
        public final double[] weights;

        public SampleBatch(List<T> items, int[] indices, double[] weights) {
            this.items = items;
            this.indices = indices;
            this.weights = weights;
        }
    }

    private final Object[] storage;
    private final double[] priorities;
    private final double alpha;
    private final double epsilon;
    private int head;
    private int size;

    public PrioritizedReplayBuffer(int capacity, double alpha, double epsilon) {
        this.storage = new Object[Math.max(1, capacity)];
        this.priorities = new double[this.storage.length];
        this.alpha = Math.max(0.0, Math.min(1.0, alpha));
        this.epsilon = Math.max(1e-6, epsilon);
    }

    public void add(T item, double initialPriority) {
        storage[head] = item;
        priorities[head] = Math.pow(Math.abs(initialPriority) + epsilon, alpha);
        head = (head + 1) % storage.length;
        if (size < storage.length) {
            size++;
        }
    }

    public void updatePriority(int index, double priority) {
        if (index >= 0 && index < size) {
            priorities[index] = Math.pow(Math.abs(priority) + epsilon, alpha);
        }
    }

    @SuppressWarnings("unchecked")
    public SampleBatch<T> sample(int batchSize, double beta, Random rng) {
        int m = Math.min(batchSize, size);
        double total = 0.0;
        for (int i = 0; i < size; i++) total += priorities[i];
        List<T> items = new ArrayList<>(m);
        int[] indices = new int[m];
        double[] weights = new double[m];
        double maxWeight = 0.0;

        for (int b = 0; b < m; b++) {
            double target = rng.nextDouble() * total;
            double cdf = 0.0;
            int idx = size - 1;
            for (int i = 0; i < size; i++) {
                cdf += priorities[i];
                if (cdf >= target) {
                    idx = i;
                    break;
                }
            }
            indices[b] = idx;
            items.add((T) storage[idx]);
            double prob = Math.max(1e-12, priorities[idx] / total);
            double w = Math.pow(size * prob, -beta);
            weights[b] = w;
            if (w > maxWeight) maxWeight = w;
        }
        if (maxWeight > 1e-12) {
            for (int b = 0; b < m; b++) weights[b] /= maxWeight;
        }
        return new SampleBatch<>(items, indices, weights);
    }

    public int size() { return size; }
    public int capacity() { return storage.length; }

    public void clear() {
        Arrays.fill(storage, null);
        Arrays.fill(priorities, 0.0);
        head = 0;
        size = 0;
    }
}
