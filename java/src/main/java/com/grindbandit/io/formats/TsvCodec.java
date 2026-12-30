package com.grindbandit.io.formats;

import java.util.ArrayList;
import java.util.List;

/**
 * Lightweight tab-separated values (TSV) encoder and decoder supporting escaped
 * tabs and newlines for deterministic experiment logs.
 */
public final class TsvCodec {

    private TsvCodec() {}

    public static String encode(List<String[]> rows) {
        StringBuilder sb = new StringBuilder();
        for (String[] row : rows) {
            for (int i = 0; i < row.length; i++) {
                if (i > 0) sb.append('\t');
                sb.append(escapeField(row[i]));
            }
            sb.append('\n');
        }
        return sb.toString();
    }

    public static List<String[]> decode(String tsv) {
        List<String[]> rows = new ArrayList<>();
        if (tsv == null || tsv.isEmpty()) return rows;
        String[] lines = tsv.split("\\r?\\n");
        for (String line : lines) {
            if (line.isEmpty()) continue;
            String[] parts = line.split("\t", -1);
            for (int i = 0; i < parts.length; i++) {
                parts[i] = unescapeField(parts[i]);
            }
            rows.add(parts);
        }
        return rows;
    }

    private static String escapeField(String s) {
        if (s == null) return "";
        return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n");
    }

    private static String unescapeField(String s) {
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if (ch == '\\' && i + 1 < s.length()) {
                char next = s.charAt(++i);
                if (next == 't') sb.append('\t');
                else if (next == 'n') sb.append('\n');
                else if (next == '\\') sb.append('\\');
                else sb.append(next);
            } else {
                sb.append(ch);
            }
        }
        return sb.toString();
    }
}
