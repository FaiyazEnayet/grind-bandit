package com.grindbandit.io;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Strict, zero-dependency RFC 8259 recursive-descent JSON parser returning
 * {@link Map}, {@link List}, {@link String}, {@link Double}, {@link Boolean},
 * or {@code null}.
 */
public final class JsonParser {

    private final String src;
    private int pos;

    private JsonParser(String src) {
        this.src = src;
        this.pos = 0;
    }

    public static Object parse(String json) {
        if (json == null) {
            throw new IllegalArgumentException("JSON input must not be null");
        }
        JsonParser parser = new JsonParser(json);
        parser.skipWhitespace();
        Object value = parser.parseValue();
        parser.skipWhitespace();
        if (parser.pos != parser.src.length()) {
            throw parser.error("Unexpected trailing content");
        }
        return value;
    }

    @SuppressWarnings("unchecked")
    public static Map<String, Object> parseObject(String json) {
        Object v = parse(json);
        if (!(v instanceof Map<?, ?> map)) {
            throw new IllegalArgumentException("Expected JSON object");
        }
        return (Map<String, Object>) map;
    }

    private Object parseValue() {
        skipWhitespace();
        if (pos >= src.length()) {
            throw error("Unexpected end of JSON input");
        }
        char ch = src.charAt(pos);
        return switch (ch) {
            case '{' -> parseObjectInternal();
            case '[' -> parseArrayInternal();
            case '"' -> parseString();
            case 't' -> parseLiteral("true", Boolean.TRUE);
            case 'f' -> parseLiteral("false", Boolean.FALSE);
            case 'n' -> parseLiteral("null", null);
            default -> {
                if (ch == '-' || (ch >= '0' && ch <= '9')) {
                    yield parseNumber();
                }
                throw error("Unexpected character '" + ch + "'");
            }
        };
    }

    private Map<String, Object> parseObjectInternal() {
        pos++; // '{'
        Map<String, Object> map = new LinkedHashMap<>();
        skipWhitespace();
        if (peek() == '}') {
            pos++;
            return map;
        }
        while (true) {
            skipWhitespace();
            if (peek() != '"') {
                throw error("Expected string key in object");
            }
            String key = parseString();
            skipWhitespace();
            if (peek() != ':') {
                throw error("Expected ':' after object key");
            }
            pos++;
            Object val = parseValue();
            map.put(key, val);
            skipWhitespace();
            char next = peek();
            if (next == '}') {
                pos++;
                return map;
            }
            if (next != ',') {
                throw error("Expected ',' or '}' in object");
            }
            pos++;
        }
    }

    private List<Object> parseArrayInternal() {
        pos++; // '['
        List<Object> list = new ArrayList<>();
        skipWhitespace();
        if (peek() == ']') {
            pos++;
            return list;
        }
        while (true) {
            list.add(parseValue());
            skipWhitespace();
            char next = peek();
            if (next == ']') {
                pos++;
                return list;
            }
            if (next != ',') {
                throw error("Expected ',' or ']' in array");
            }
            pos++;
        }
    }

    private String parseString() {
        pos++; // '"'
        StringBuilder sb = new StringBuilder();
        while (pos < src.length()) {
            char ch = src.charAt(pos++);
            if (ch == '"') {
                return sb.toString();
            }
            if (ch == '\\') {
                if (pos >= src.length()) {
                    throw error("Unterminated escape sequence");
                }
                char esc = src.charAt(pos++);
                switch (esc) {
                    case '"' -> sb.append('"');
                    case '\\' -> sb.append('\\');
                    case '/' -> sb.append('/');
                    case 'b' -> sb.append('\b');
                    case 'f' -> sb.append('\f');
                    case 'n' -> sb.append('\n');
                    case 'r' -> sb.append('\r');
                    case 't' -> sb.append('\t');
                    case 'u' -> {
                        if (pos + 4 > src.length()) {
                            throw error("Invalid unicode escape");
                        }
                        String hex = src.substring(pos, pos + 4);
                        pos += 4;
                        try {
                            sb.append((char) Integer.parseInt(hex, 16));
                        } catch (NumberFormatException ex) {
                            throw error("Invalid unicode hex digits: " + hex);
                        }
                    }
                    default -> throw error("Invalid escape character '\\" + esc + "'");
                }
            } else if (ch < 0x20) {
                throw error("Unescaped control character in string");
            } else {
                sb.append(ch);
            }
        }
        throw error("Unterminated string");
    }

    private Object parseLiteral(String literal, Object value) {
        if (src.startsWith(literal, pos)) {
            pos += literal.length();
            return value;
        }
        throw error("Expected literal '" + literal + "'");
    }

    private Double parseNumber() {
        int start = pos;
        if (peek() == '-') {
            pos++;
        }
        if (peek() == '0') {
            pos++;
        } else if (isDigit(peek())) {
            while (isDigit(peek())) {
                pos++;
            }
        } else {
            throw error("Invalid number");
        }
        if (peek() == '.') {
            pos++;
            if (!isDigit(peek())) {
                throw error("Expected digit after decimal point");
            }
            while (isDigit(peek())) {
                pos++;
            }
        }
        if (peek() == 'e' || peek() == 'E') {
            pos++;
            if (peek() == '+' || peek() == '-') {
                pos++;
            }
            if (!isDigit(peek())) {
                throw error("Expected digit in exponent");
            }
            while (isDigit(peek())) {
                pos++;
            }
        }
        String token = src.substring(start, pos);
        double parsed = Double.parseDouble(token);
        if (!Double.isFinite(parsed)) {
            throw error("Number overflowed to non-finite double: " + token);
        }
        return parsed;
    }

    private void skipWhitespace() {
        while (pos < src.length()) {
            char ch = src.charAt(pos);
            if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
                pos++;
            } else {
                break;
            }
        }
    }

    private char peek() {
        return pos < src.length() ? src.charAt(pos) : '\0';
    }

    private static boolean isDigit(char ch) {
        return ch >= '0' && ch <= '9';
    }

    private IllegalArgumentException error(String message) {
        return new IllegalArgumentException(message + " at position " + pos);
    }

    public static double[] asDoubleArray(Object obj, String field) {
        if (!(obj instanceof List<?> list)) {
            throw new IllegalArgumentException("Expected array for field '" + field + "'");
        }
        double[] out = new double[list.size()];
        for (int i = 0; i < list.size(); i++) {
            Object item = list.get(i);
            if (!(item instanceof Number num)) {
                throw new IllegalArgumentException("Expected number at " + field + "[" + i + "]");
            }
            out[i] = num.doubleValue();
        }
        return out;
    }

    public static double asDouble(Object obj, String field) {
        if (!(obj instanceof Number num)) {
            throw new IllegalArgumentException("Expected number for field '" + field + "'");
        }
        return num.doubleValue();
    }

    public static int asInt(Object obj, String field) {
        if (!(obj instanceof Number num)) {
            throw new IllegalArgumentException("Expected integer for field '" + field + "'");
        }
        return num.intValue();
    }

    public static String asString(Object obj, String field) {
        if (!(obj instanceof String s)) {
            throw new IllegalArgumentException("Expected string for field '" + field + "'");
        }
        return s;
    }
}
