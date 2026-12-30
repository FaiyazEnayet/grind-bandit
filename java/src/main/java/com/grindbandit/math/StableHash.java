package com.grindbandit.math;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

/**
 * Deterministic SHA-256 based fold and cluster hashing matching Python's
 * {@code ope_estimators._fold_assignment} and {@code ope_policy_learning._split_rows}
 * identically bit-for-bit.
 */
public final class StableHash {

    public record FoldAssignment(int[] folds, String method) {
    }

    private StableHash() {
    }

    /**
     * Computes the big-endian unsigned 64-bit integer from the first 8 bytes
     * of {@code SHA-256(key.getBytes(UTF_8))}.
     */
    public static long sha256Prefix64(String key) {
        MathGuards.requireNonNull(key, "key");
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(key.getBytes(StandardCharsets.UTF_8));
            long value = 0L;
            for (int i = 0; i < 8; i++) {
                value = (value << 8) | (digest[i] & 0xFFL);
            }
            return value;
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 MessageDigest is unavailable", ex);
        }
    }

    /**
     * Unsigned modulo of a 64-bit hash prefix against a positive fold count,
     * matching Python's {@code int.from_bytes(digest[:8], "big") % folds}.
     */
    public static int hashBucket(String key, int numBuckets) {
        MathGuards.requirePositiveInt(numBuckets, "numBuckets");
        long h = sha256Prefix64(key);
        return (int) Long.remainderUnsigned(h, numBuckets);
    }

    /**
     * Normalized hash value in {@code [0, 1)} matching Python's
     * {@code int.from_bytes(digest[:8], "big") / 2**64}.
     */
    public static double hashUnit(String key) {
        long h = sha256Prefix64(key);
        long hi = h >>> 11;
        return hi * 0x1.0p-53;
    }

    /**
     * Deterministic fold assignment by attempt ID, matching Python's
     * {@code ope_estimators._fold_assignment} including the round-robin
     * hash-rank fallback when hashing leaves any fold empty.
     */
    public static FoldAssignment assignFolds(String[] attemptIds, int folds) {
        MathGuards.requireNonNull(attemptIds, "attemptIds");
        MathGuards.requireAtLeast(folds, 2, "folds");
        int n = attemptIds.length;
        long[] digests = new long[n];
        int[] assignment = new int[n];
        Set<Integer> seen = new HashSet<>();
        for (int i = 0; i < n; i++) {
            long d = sha256Prefix64(attemptIds[i]);
            digests[i] = d;
            int f = (int) Long.remainderUnsigned(d, folds);
            assignment[i] = f;
            seen.add(f);
        }
        if (seen.size() < folds) {
            Integer[] ranked = new Integer[n];
            for (int i = 0; i < n; i++) {
                ranked[i] = i;
            }
            Arrays.sort(ranked, (a, b) -> {
                int cmp = Long.compareUnsigned(digests[a], digests[b]);
                return cmp != 0 ? cmp : Integer.compare(a, b);
            });
            int[] rankAssignment = new int[n];
            for (int rank = 0; rank < n; rank++) {
                rankAssignment[ranked[rank]] = rank % folds;
            }
            return new FoldAssignment(rankAssignment, "attempt_id_hash_rank");
        }
        return new FoldAssignment(assignment, "attempt_id_hash");
    }

    public static String sha256Hex(String input) {
        MathGuards.requireNonNull(input, "input");
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(input.getBytes(StandardCharsets.UTF_8));
            StringBuilder sb = new StringBuilder(digest.length * 2);
            for (byte b : digest) {
                sb.append(Character.forDigit((b >>> 4) & 0xF, 16));
                sb.append(Character.forDigit(b & 0xF, 16));
            }
            return sb.toString();
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 MessageDigest is unavailable", ex);
        }
    }
}
