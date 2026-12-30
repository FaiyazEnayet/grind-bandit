package com.grindbandit.io;

import java.util.Collection;
import java.util.Iterator;
import java.util.Map;

/**
 * Zero-dependency deterministic JSON serializer emitting RFC 8259 compliant
 * output with full double-precision representation.
 */
public final class JsonWriter {

    private JsonWriter() {
    }

    public static String stringify(Object value) {
        return stringify(value, false);
    }

    public static String pretty(Object value) {
        return stringify(value, true);
    }

    public static String stringify(Object value, boolean pretty) {
        StringBuilder sb = new StringBuilder(256);
        writeValue(sb, value, pretty, 0);
        return sb.toString();
    }

    private static void writeValue(StringBuilder sb, Object value, boolean pretty, int depth) {
        if (value == null) {
            sb.append("null");
        } else if (value instanceof Boolean b) {
            sb.append(b ? "true" : "false");
        } else if (value instanceof Integer || value instanceof Long || value instanceof Short || value instanceof Byte) {
            sb.append(value);
        } else if (value instanceof Double d) {
            if (!Double.isFinite(d)) {
                throw new IllegalArgumentException("JSON cannot encode non-finite double: " + d);
            }
            sb.append(d == 0.0 ? "0.0" : Double.toString(d));
        } else if (value instanceof Float f) {
            if (!Float.isFinite(f)) {
                throw new IllegalArgumentException("JSON cannot encode non-finite float: " + f);
            }
            sb.append(Float.toString(f));
        } else if (value instanceof Number n) {
            sb.append(n);
        } else if (value instanceof String s) {
            writeString(sb, s);
        } else if (value instanceof Map<?, ?> map) {
            writeObject(sb, map, pretty, depth);
        } else if (value instanceof Collection<?> col) {
            writeCollection(sb, col, pretty, depth);
        } else if (value instanceof double[] arr) {
            writeDoubleArray(sb, arr);
        } else if (value instanceof int[] arr) {
            writeIntArray(sb, arr);
        } else if (value instanceof Object[] arr) {
            sb.append('[');
            for (int i = 0; i < arr.length; i++) {
                if (i > 0) {
                    sb.append(pretty ? ", " : ",");
                }
                writeValue(sb, arr[i], pretty, depth + 1);
            }
            sb.append(']');
        } else {
            writeString(sb, String.valueOf(value));
        }
    }

    private static void writeObject(StringBuilder sb, Map<?, ?> map, boolean pretty, int depth) {
        sb.append('{');
        if (map.isEmpty()) {
            sb.append('}');
            return;
        }
        Iterator<? extends Map.Entry<?, ?>> it = map.entrySet().iterator();
        boolean first = true;
        while (it.hasNext()) {
            Map.Entry<?, ?> entry = it.next();
            if (!first) {
                sb.append(',');
            }
            first = false;
            if (pretty) {
                sb.append('\n');
                indent(sb, depth + 1);
            }
            writeString(sb, String.valueOf(entry.getKey()));
            sb.append(pretty ? ": " : ":");
            writeValue(sb, entry.getValue(), pretty, depth + 1);
        }
        if (pretty) {
            sb.append('\n');
            indent(sb, depth);
        }
        sb.append('}');
    }

    private static void writeCollection(StringBuilder sb, Collection<?> col, boolean pretty, int depth) {
        sb.append('[');
        if (col.isEmpty()) {
            sb.append(']');
            return;
        }
        boolean multiline = pretty && col.size() > 3;
        int i = 0;
        for (Object item : col) {
            if (i > 0) {
                sb.append(',');
            }
            if (multiline) {
                sb.append('\n');
                indent(sb, depth + 1);
            } else if (pretty && i > 0) {
                sb.append(' ');
            }
            writeValue(sb, item, pretty, depth + 1);
            i++;
        }
        if (multiline) {
            sb.append('\n');
            indent(sb, depth);
        }
        sb.append(']');
    }

    private static void writeDoubleArray(StringBuilder sb, double[] arr) {
        sb.append('[');
        for (int i = 0; i < arr.length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            double d = arr[i];
            if (!Double.isFinite(d)) {
                throw new IllegalArgumentException("JSON cannot encode non-finite double: " + d);
            }
            sb.append(d == 0.0 ? "0.0" : Double.toString(d));
        }
        sb.append(']');
    }

    private static void writeIntArray(StringBuilder sb, int[] arr) {
        sb.append('[');
        for (int i = 0; i < arr.length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(arr[i]);
        }
        sb.append(']');
    }

    public static void writeString(StringBuilder sb, String s) {
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            switch (ch) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\b' -> sb.append("\\b");
                case '\f' -> sb.append("\\f");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                default -> {
                    if (ch < 0x20) {
                        sb.append(String.format("\\u%04x", (int) ch));
                    } else {
                        sb.append(ch);
                    }
                }
            }
        }
        sb.append('"');
    }

    private static void indent(StringBuilder sb, int depth) {
        for (int i = 0; i < depth; i++) {
            sb.append("  ");
        }
    }
}
