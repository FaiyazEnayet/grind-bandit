package com.grindbandit.monitoring;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.BooleanSupplier;

/**
 * Registry executing named readiness and liveness probes with aggregated
 * healthy status reporting for CLI and batch pipeline runners.
 */
public final class HealthCheckRegistry {

    private final Map<String, BooleanSupplier> checks = new LinkedHashMap<>();

    public HealthCheckRegistry register(String name, BooleanSupplier probe) {
        checks.put(name, probe);
        return this;
    }

    public Map<String, Boolean> runAll() {
        Map<String, Boolean> results = new LinkedHashMap<>();
        for (Map.Entry<String, BooleanSupplier> e : checks.entrySet()) {
            boolean ok;
            try {
                ok = e.getValue().getAsBoolean();
            } catch (RuntimeException ex) {
                ok = false;
            }
            results.put(e.getKey(), ok);
        }
        return results;
    }

    public boolean allHealthy() {
        for (boolean ok : runAll().values()) {
            if (!ok) return false;
        }
        return true;
    }
}
