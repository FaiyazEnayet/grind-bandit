package com.grindbandit.replay;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Immutable-view sequential episode trajectory capturing state, action,
 * reward, and logging propensity transitions with discounted return helpers.
 */
public final class EpisodeTrajectory {

    public static final class Step {
        public final int stepIndex;
        public final int action;
        public final double reward;
        public final double propensity;
        public final double[] context;

        public Step(int stepIndex, int action, double reward, double propensity, double[] context) {
            this.stepIndex = stepIndex;
            this.action = action;
            this.reward = reward;
            this.propensity = propensity;
            this.context = context == null ? new double[0] : context.clone();
        }
    }

    private final String episodeId;
    private final List<Step> steps = new ArrayList<>();

    public EpisodeTrajectory(String episodeId) {
        this.episodeId = episodeId;
    }

    public void addStep(int action, double reward, double propensity, double[] context) {
        steps.add(new Step(steps.size(), action, reward, propensity, context));
    }

    public String episodeId() { return episodeId; }
    public int length() { return steps.size(); }
    public List<Step> steps() { return Collections.unmodifiableList(steps); }

    public double totalReward() {
        double s = 0.0;
        for (Step st : steps) s += st.reward;
        return s;
    }

    public double discountedReturn(double gamma) {
        double ret = 0.0;
        double pow = 1.0;
        for (Step st : steps) {
            ret += pow * st.reward;
            pow *= gamma;
        }
        return ret;
    }

    public double minPropensity() {
        double m = Double.POSITIVE_INFINITY;
        for (Step st : steps) {
            if (st.propensity < m) m = st.propensity;
        }
        return Double.isFinite(m) ? m : 0.0;
    }
}
