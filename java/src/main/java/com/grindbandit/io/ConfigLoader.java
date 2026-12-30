package com.grindbandit.io;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Deterministic key=value configuration parser with typed accessors, defaults,
 * and CLI override support.
 */
public final class ConfigLoader {

    private final Map<String, String> values;

    public ConfigLoader(Map<String, String> values) {
        this.values = Collections.unmodifiableMap(new LinkedHashMap<>(values));
    }

    public static ConfigLoader parseProperties(String content) {
        Map<String, String> map = new LinkedHashMap<>();
        if (content == null || content.isEmpty()) {
            return new ConfigLoader(map);
        }
        for (String rawLine : content.split("\\R")) {
            String line = rawLine.trim();
            if (line.isEmpty() || line.startsWith("#") || line.startsWith(";")) {
                continue;
            }
            int eq = line.indexOf('=');
            if (eq <= 0) {
                throw new IllegalArgumentException("Malformed config line: " + rawLine);
            }
            String key = line.substring(0, eq).trim();
            String val = line.substring(eq + 1).trim();
            map.put(key, val);
        }
        return new ConfigLoader(map);
    }

    public static ConfigLoader parseCliArgs(String[] args) {
        Map<String, String> map = new LinkedHashMap<>();
        if (args == null) {
            return new ConfigLoader(map);
        }
        for (int i = 0; i < args.length; i++) {
            String token = args[i];
            if (!token.startsWith("--")) {
                continue;
            }
            String body = token.substring(2);
            int eq = body.indexOf('=');
            if (eq > 0) {
                map.put(body.substring(0, eq), body.substring(eq + 1));
            } else if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                map.put(body, args[++i]);
            } else {
                map.put(body, "true");
            }
        }
        return new ConfigLoader(map);
    }

    public ConfigLoader mergeWith(ConfigLoader overrides) {
        Map<String, String> merged = new LinkedHashMap<>(this.values);
        merged.putAll(overrides.values);
        return new ConfigLoader(merged);
    }

    public boolean contains(String key) {
        return values.containsKey(key);
    }

    public String getString(String key, String defaultValue) {
        return values.getOrDefault(key, defaultValue);
    }

    public int getInt(String key, int defaultValue) {
        String raw = values.get(key);
        if (raw == null) {
            return defaultValue;
        }
        return Integer.parseInt(raw.trim());
    }

    public long getLong(String key, long defaultValue) {
        String raw = values.get(key);
        if (raw == null) {
            return defaultValue;
        }
        return Long.parseLong(raw.trim());
    }

    public double getDouble(String key, double defaultValue) {
        String raw = values.get(key);
        if (raw == null) {
            return defaultValue;
        }
        double v = Double.parseDouble(raw.trim());
        if (!Double.isFinite(v)) {
            throw new IllegalArgumentException("Non-finite double for key " + key + ": " + raw);
        }
        return v;
    }

    public boolean getBoolean(String key, boolean defaultValue) {
        String raw = values.get(key);
        if (raw == null) {
            return defaultValue;
        }
        return switch (raw.trim().toLowerCase(java.util.Locale.ROOT)) {
            case "true", "1", "yes", "on" -> true;
            case "false", "0", "no", "off" -> false;
            default -> throw new IllegalArgumentException("Invalid boolean for key " + key + ": " + raw);
        };
    }

    public Map<String, String> asMap() {
        return values;
    }
}
