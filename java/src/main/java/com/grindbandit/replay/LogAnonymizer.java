package com.grindbandit.replay;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;

/**
 * Deterministic salted SHA-256 pseudonymizer for stripping user identifiers
 * from offline replay logs while preserving join consistency.
 */
public final class LogAnonymizer {

    private final String salt;

    public LogAnonymizer(String salt) {
        this.salt = salt == null ? "" : salt;
    }

    public String pseudonymize(String rawId) {
        if (rawId == null || rawId.isEmpty()) {
            return "";
        }
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] hash = md.digest((salt + ":" + rawId).getBytes(StandardCharsets.UTF_8));
            StringBuilder hex = new StringBuilder(16);
            for (int i = 0; i < 8; i++) {
                hex.append(String.format("%02x", hash[i]));
            }
            return "anon_" + hex;
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    public int hashBucket(String rawId, int numBuckets) {
        String p = pseudonymize(rawId);
        return Math.floorMod(p.hashCode(), Math.max(1, numBuckets));
    }
}
