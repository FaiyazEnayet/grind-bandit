package com.grindbandit;

import java.util.Objects;

/**
 * Lightweight zero-dependency assertion utilities for the standalone Java test suite.
 */
public final class TestAssert {

    private static int assertions = 0;

    private TestAssert() {
    }

    public static void resetCount() {
        assertions = 0;
    }

    public static int assertionCount() {
        return assertions;
    }

    public static void assertTrue(boolean condition, String message) {
        assertions++;
        if (!condition) {
            throw new AssertionError("Expected true: " + message);
        }
    }

    public static void assertFalse(boolean condition, String message) {
        assertions++;
        if (condition) {
            throw new AssertionError("Expected false: " + message);
        }
    }

    public static void assertEquals(Object expected, Object actual, String message) {
        assertions++;
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(message + " | expected=" + expected + " actual=" + actual);
        }
    }

    public static void assertEquals(int expected, int actual, String message) {
        assertions++;
        if (expected != actual) {
            throw new AssertionError(message + " | expected=" + expected + " actual=" + actual);
        }
    }

    public static void assertEquals(long expected, long actual, String message) {
        assertions++;
        if (expected != actual) {
            throw new AssertionError(message + " | expected=" + expected + " actual=" + actual);
        }
    }

    public static void assertNear(double expected, double actual, double tol, String message) {
        assertions++;
        if (Double.isNaN(actual) || Double.isInfinite(actual) || Math.abs(expected - actual) > tol) {
            throw new AssertionError(message + " | expected=" + expected + " actual=" + actual
                    + " diff=" + Math.abs(expected - actual) + " tol=" + tol);
        }
    }

    public static void assertArrayNear(double[] expected, double[] actual, double tol, String message) {
        assertions++;
        if (expected.length != actual.length) {
            throw new AssertionError(message + " | length mismatch expected=" + expected.length
                    + " actual=" + actual.length);
        }
        for (int i = 0; i < expected.length; i++) {
            assertNear(expected[i], actual[i], tol, message + "[" + i + "]");
        }
    }

    public static void assertFinite(double value, String message) {
        assertions++;
        if (!Double.isFinite(value)) {
            throw new AssertionError(message + " | expected finite value, got " + value);
        }
    }

    public static void assertThrows(Class<? extends Throwable> expectedType, Runnable action, String message) {
        assertions++;
        try {
            action.run();
        } catch (Throwable t) {
            if (expectedType.isInstance(t)) {
                return;
            }
            throw new AssertionError(message + " | expected " + expectedType.getSimpleName()
                    + " but got " + t.getClass().getSimpleName() + ": " + t.getMessage(), t);
        }
        throw new AssertionError(message + " | expected " + expectedType.getSimpleName() + " to be thrown");
    }

    public static void assertInRange(double value, double lo, double hi, String message) {
        assertions++;
        if (Double.isNaN(value) || value < lo || value > hi) {
            throw new AssertionError(message + " | value=" + value + " outside [" + lo + ", " + hi + "]");
        }
    }
}
