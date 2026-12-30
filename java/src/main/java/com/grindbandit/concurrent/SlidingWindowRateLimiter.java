package com.grindbandit.concurrent;

import java.util.ArrayDeque;
import java.util.Deque;

/**
 * Thread-safe sliding window rate limiter bounding exploration event volume
 * or diagnostic log emissions per time window.
 */
public final class SlidingWindowRateLimiter {

    private final int maxEvents;
    private final long windowMillis;
    private final Deque<Long> timestamps = new ArrayDeque<>();

    public SlidingWindowRateLimiter(int maxEvents, long windowMillis) {
        if (maxEvents <= 0 || windowMillis <= 0) {
            throw new IllegalArgumentException("maxEvents and windowMillis must be positive");
        }
        this.maxEvents = maxEvents;
        this.windowMillis = windowMillis;
    }

    public synchronized boolean tryAcquire(long nowMillis) {
        evictExpired(nowMillis);
        if (timestamps.size() < maxEvents) {
            timestamps.addLast(nowMillis);
            return true;
        }
        return false;
    }

    public synchronized int currentCount(long nowMillis) {
        evictExpired(nowMillis);
        return timestamps.size();
    }

    private void evictExpired(long nowMillis) {
        long cutoff = nowMillis - windowMillis;
        while (!timestamps.isEmpty() && timestamps.peekFirst() <= cutoff) {
            timestamps.pollFirst();
        }
    }
}
