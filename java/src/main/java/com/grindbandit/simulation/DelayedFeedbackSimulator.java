package com.grindbandit.simulation;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.List;
import java.util.PriorityQueue;

/**
 * Event queue simulating delayed bandit feedback where outcomes arrive after
 * variable conversion lags and may be right-censored past an observation horizon.
 */
public final class DelayedFeedbackSimulator {

    public record PendingReward(String id, int arm, long exposedAt, long arrivesAt, double reward)
            implements Comparable<PendingReward> {
        @Override
        public int compareTo(PendingReward other) {
            int cmp = Long.compare(this.arrivesAt, other.arrivesAt);
            return cmp != 0 ? cmp : this.id.compareTo(other.id);
        }
    }

    private final PriorityQueue<PendingReward> queue = new PriorityQueue<>();
    private final long maxObservationWindow;
    private long censoredCount;
    private long deliveredCount;

    public DelayedFeedbackSimulator(long maxObservationWindow) {
        this.maxObservationWindow = MathGuards.requireAtLeast((int) Math.min(maxObservationWindow, Integer.MAX_VALUE), 1,
                "maxObservationWindow");
    }

    public void schedule(String id, int arm, long exposedAt, long delay, double reward) {
        MathGuards.requireNonBlank(id, "id");
        if (delay < 0) {
            throw new IllegalArgumentException("delay must be >= 0");
        }
        MathGuards.requireFinite(reward, "reward");
        if (delay > maxObservationWindow) {
            censoredCount++;
            return;
        }
        queue.add(new PendingReward(id, arm, exposedAt, exposedAt + delay, reward));
    }

    public List<PendingReward> pollArrived(long currentTime) {
        List<PendingReward> arrived = new ArrayList<>();
        while (!queue.isEmpty() && queue.peek().arrivesAt() <= currentTime) {
            arrived.add(queue.poll());
            deliveredCount++;
        }
        return arrived;
    }

    public int pendingCount() {
        return queue.size();
    }

    public long deliveredCount() {
        return deliveredCount;
    }

    public long censoredCount() {
        return censoredCount;
    }
}
