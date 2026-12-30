package com.grindbandit.io.pipeline;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Append-only in-memory JSON Lines (JSONL) event store with deterministic
 * serialization, schema-key filtering, and bounded slice queries.
 */
public final class JsonlEventStore {

    public static final class EventRecord {
        public final long sequenceId;
        public final long timestampMs;
        public final String eventType;
        public final Map<String, Object> fields;

        public EventRecord(long sequenceId, long timestampMs, String eventType, Map<String, Object> fields) {
            this.sequenceId = sequenceId;
            this.timestampMs = timestampMs;
            this.eventType = eventType;
            this.fields = Collections.unmodifiableMap(new LinkedHashMap<>(fields));
        }

        public String toJsonLine() {
            StringBuilder sb = new StringBuilder();
            sb.append("{\"seq\":").append(sequenceId);
            sb.append(",\"ts\":").append(timestampMs);
            sb.append(",\"type\":").append(quote(eventType));
            for (Map.Entry<String, Object> e : fields.entrySet()) {
                sb.append(',').append(quote(e.getKey())).append(':').append(encodeValue(e.getValue()));
            }
            sb.append('}');
            return sb.toString();
        }
    }

    private final List<EventRecord> records = new ArrayList<>();
    private long nextSeq = 1L;

    public synchronized EventRecord append(long timestampMs, String eventType, Map<String, Object> fields) {
        if (eventType == null || eventType.isEmpty()) {
            throw new IllegalArgumentException("eventType must be non-empty");
        }
        EventRecord rec = new EventRecord(nextSeq++, timestampMs, eventType,
                fields == null ? Collections.emptyMap() : fields);
        records.add(rec);
        return rec;
    }

    public synchronized int size() {
        return records.size();
    }

    public synchronized List<EventRecord> all() {
        return Collections.unmodifiableList(new ArrayList<>(records));
    }

    public synchronized List<EventRecord> filterByType(String eventType) {
        List<EventRecord> out = new ArrayList<>();
        for (EventRecord r : records) {
            if (r.eventType.equals(eventType)) {
                out.add(r);
            }
        }
        return out;
    }

    public synchronized List<EventRecord> filterByTimeRange(long startInclusiveMs, long endInclusiveMs) {
        List<EventRecord> out = new ArrayList<>();
        for (EventRecord r : records) {
            if (r.timestampMs >= startInclusiveMs && r.timestampMs <= endInclusiveMs) {
                out.add(r);
            }
        }
        return out;
    }

    public synchronized List<EventRecord> tail(int limit) {
        if (limit <= 0 || records.isEmpty()) {
            return Collections.emptyList();
        }
        int start = Math.max(0, records.size() - limit);
        return new ArrayList<>(records.subList(start, records.size()));
    }

    public synchronized String exportJsonl() {
        StringBuilder sb = new StringBuilder();
        for (EventRecord r : records) {
            sb.append(r.toJsonLine()).append('\n');
        }
        return sb.toString();
    }

    public synchronized Map<String, Integer> countByType() {
        Map<String, Integer> counts = new LinkedHashMap<>();
        for (EventRecord r : records) {
            counts.merge(r.eventType, 1, Integer::sum);
        }
        return counts;
    }

    public synchronized void clear() {
        records.clear();
        nextSeq = 1L;
    }

    private static String encodeValue(Object value) {
        if (value == null) {
            return "null";
        }
        if (value instanceof Boolean || value instanceof Integer || value instanceof Long) {
            return value.toString();
        }
        if (value instanceof Double d) {
            return Double.isFinite(d) ? Double.toString(d) : "null";
        }
        if (value instanceof Float f) {
            return Float.isFinite(f) ? Float.toString(f) : "null";
        }
        if (value instanceof Number n) {
            return n.toString();
        }
        return quote(value.toString());
    }

    private static String quote(String s) {
        StringBuilder sb = new StringBuilder(s.length() + 2);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        sb.append('"');
        return sb.toString();
    }
}
