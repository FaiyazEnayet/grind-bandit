package com.grindbandit.io.formats;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

/**
 * Typed key-value configuration parser supporting comments, integer/double/boolean
 * coercion, and deterministic serialization for reproducible CLI runs.
 */
public final class PropertiesConfig {

    private final Map<String, String> values = new LinkedHashMap<>();

    public static PropertiesConfig parse(String text) {
        PropertiesConfig cfg = new PropertiesConfig();
        if (text == null) return cfg;
        for (String rawLine : text.split("\\r?\\n")) {
            String line = rawLine.trim();
            if (line.isEmpty() || line.startsWith("#")) continue;
            int eq = line.indexOf('=');
            if (eq <= 0) continue;
            String key = line.substring(0, eq).trim();
            String val = line.substring(eq + 1).trim();
            cfg.values.put(key, val);
        }
        return cfg;
    }

    public PropertiesConfig set(String key, String value) {
        values.put(key, value);
        return this;
    }

    public String getString(String key, String fallback) {
        return values.getOrDefault(key, fallback);
    }

    public int getInt(String key, int fallback) {
        String v = values.get(key);
        return v == null ? fallback : Integer.parseInt(v);
    }

    public double getDouble(String key, double fallback) {
        String v = values.get(key);
        return v == null ? fallback : Double.parseDouble(v);
    }

    public boolean getBoolean(String key, boolean fallback) {
        String v = values.get(key);
        return v == null ? fallback : Boolean.parseBoolean(v);
    }

    public Set<String> keys() {
        return values.keySet();
    }

    public String format() {
        StringBuilder sb = new StringBuilder();
        for (Map.Entry<String, String> e : values.entrySet()) {
            sb.append(e.getKey()).append('=').append(e.getValue()).append('\n');
        }
        return sb.toString();
    }
}
