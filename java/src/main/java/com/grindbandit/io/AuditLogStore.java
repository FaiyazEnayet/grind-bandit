package com.grindbandit.io;

import com.grindbandit.math.MathGuards;
import com.grindbandit.math.StableHash;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Append-only hash-chained audit log store for recording deterministic experiment
 * decisions, gate verdicts, and propensity checks with tamper verification.
 */
public final class AuditLogStore {

    public record AuditEntry(
            long sequence,
            String eventType,
            String payloadJson,
            String previousHash,
            String entryHash) {
    }

    private static final String GENESIS_HASH = "0".repeat(64);
    private final List<AuditEntry> entries = new ArrayList<>();

    public synchronized AuditEntry append(String eventType, String payloadJson) {
        MathGuards.requireNonBlank(eventType, "eventType");
        MathGuards.requireNonNull(payloadJson, "payloadJson");
        long seq = entries.size();
        String prev = seq == 0 ? GENESIS_HASH : entries.get(entries.size() - 1).entryHash();
        String hash = computeHash(seq, eventType, payloadJson, prev);
        AuditEntry entry = new AuditEntry(seq, eventType, payloadJson, prev, hash);
        entries.add(entry);
        return entry;
    }

    public synchronized boolean verifyChain() {
        String expectedPrev = GENESIS_HASH;
        for (int i = 0; i < entries.size(); i++) {
            AuditEntry e = entries.get(i);
            if (e.sequence() != i) {
                return false;
            }
            if (!expectedPrev.equals(e.previousHash())) {
                return false;
            }
            String expectedHash = computeHash(e.sequence(), e.eventType(), e.payloadJson(), e.previousHash());
            if (!expectedHash.equals(e.entryHash())) {
                return false;
            }
            expectedPrev = e.entryHash();
        }
        return true;
    }

    public synchronized int size() {
        return entries.size();
    }

    public synchronized List<AuditEntry> entries() {
        return Collections.unmodifiableList(new ArrayList<>(entries));
    }

    public synchronized List<AuditEntry> filterByType(String eventType) {
        List<AuditEntry> out = new ArrayList<>();
        for (AuditEntry e : entries) {
            if (e.eventType().equals(eventType)) {
                out.add(e);
            }
        }
        return out;
    }

    public synchronized String toJsonLines() {
        StringBuilder sb = new StringBuilder();
        for (AuditEntry e : entries) {
            sb.append("{\"seq\":").append(e.sequence()).append(",\"type\":");
            JsonWriter.writeString(sb, e.eventType());
            sb.append(",\"payload\":").append(e.payloadJson()).append(",\"prev\":");
            JsonWriter.writeString(sb, e.previousHash());
            sb.append(",\"hash\":");
            JsonWriter.writeString(sb, e.entryHash());
            sb.append("}\n");
        }
        return sb.toString();
    }

    private static String computeHash(long seq, String type, String payload, String prev) {
        return StableHash.sha256Hex(seq + "|" + type + "|" + payload + "|" + prev);
    }
}
