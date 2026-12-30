package com.grindbandit.policies;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Versioned policy branch registry matching {@code grindbandit.policies.registry}.
 */
public final class PolicyRegistry {

    public static final String POLICY_VERSION = "policy-v1";

    public record PolicyMetadata(String name, String status, String description) {
        public boolean isProduction() {
            return "production".equals(status);
        }
    }

    public static final List<String> POLICY_NAMES = List.of(
            "lints",
            "shortest_duration",
            "weakest_topic",
            "due_first",
            "cost_aware_lints",
            "constrained_lints");

    private static final Map<String, PolicyMetadata> REGISTRY;

    static {
        Map<String, PolicyMetadata> map = new LinkedHashMap<>();
        map.put("lints", new PolicyMetadata(
                "lints", "production",
                "Thompson sampling over the linear context model (LinearThompsonPolicy)."));
        map.put("shortest_duration", new PolicyMetadata(
                "shortest_duration", "shadow",
                "Shortest expected duration first from leave-one-problem-out difficulty means."));
        map.put("weakest_topic", new PolicyMetadata(
                "weakest_topic", "shadow",
                "Largest gap on the problem's weakest topic first, ignoring duration."));
        map.put("due_first", new PolicyMetadata(
                "due_first", "shadow",
                "Due spaced reviews first ordered by interval since practice, then new practice."));
        map.put("cost_aware_lints", new PolicyMetadata(
                "cost_aware_lints", "shadow",
                "Contextual cost-aware LinTS: sampled score minus lambda times expected minutes."));
        map.put("constrained_lints", new PolicyMetadata(
                "constrained_lints", "shadow",
                "LinTS among problems whose expected minutes fit the remaining budget."));
        REGISTRY = Collections.unmodifiableMap(map);
    }

    private PolicyRegistry() {
    }

    public static Map<String, PolicyMetadata> entries() {
        return REGISTRY;
    }

    public static PolicyMetadata get(String name) {
        PolicyMetadata meta = REGISTRY.get(name);
        if (meta == null) {
            throw new IllegalArgumentException("Unknown policy: " + name);
        }
        return meta;
    }

    public static String activeProductionPolicy() {
        for (PolicyMetadata entry : REGISTRY.values()) {
            if (entry.isProduction()) {
                return entry.name();
            }
        }
        throw new IllegalStateException("No production policy in registry");
    }
}
