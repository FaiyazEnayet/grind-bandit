package com.grindbandit.concurrent;

import java.util.ArrayList;
import java.util.List;

/**
 * Thread-safe fixed-capacity ring buffer for capturing recent online bandit
 * reward events and latency metrics without unbounded heap growth.
 */
public final class BoundedRingBuffer<T> {

    private final Object[] storage;
    private int head;
    private int count;

    public BoundedRingBuffer(int capacity) {
        if (capacity <= 0) {
            throw new IllegalArgumentException("capacity must be positive");
        }
        this.storage = new Object[capacity];
    }

    public synchronized void add(T item) {
        storage[head] = item;
        head = (head + 1) % storage.length;
        if (count < storage.length) {
            count++;
        }
    }

    @SuppressWarnings("unchecked")
    public synchronized List<T> snapshot() {
        List<T> out = new ArrayList<>(count);
        int start = (head - count + storage.length) % storage.length;
        for (int i = 0; i < count; i++) {
            out.add((T) storage[(start + i) % storage.length]);
        }
        return out;
    }

    public synchronized int size() {
        return count;
    }

    public int capacity() {
        return storage.length;
    }

    public synchronized void clear() {
        for (int i = 0; i < storage.length; i++) storage[i] = null;
        head = 0;
        count = 0;
    }
}
