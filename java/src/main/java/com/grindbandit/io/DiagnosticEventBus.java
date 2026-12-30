package com.grindbandit.io;

import com.grindbandit.math.MathGuards;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Consumer;

/**
 * Lightweight synchronous publish-subscribe event bus for diagnostic telemetry
 * across simulations, sweeps, and off-policy evaluation gates.
 */
public final class DiagnosticEventBus {

    public record DiagnosticEvent(
            long sequence,
            String topic,
            String message,
            Map<String, Double> metrics) {
        public DiagnosticEvent {
            MathGuards.requireNonBlank(topic, "topic");
            MathGuards.requireNonNull(message, "message");
            metrics = metrics == null
                    ? Collections.emptyMap()
                    : Collections.unmodifiableMap(new LinkedHashMap<>(metrics));
        }
    }

    private final Map<String, List<Consumer<DiagnosticEvent>>> subscribers = new LinkedHashMap<>();
    private final List<DiagnosticEvent> history = new ArrayList<>();
    private long nextSeq = 0;

    public synchronized void subscribe(String topic, Consumer<DiagnosticEvent> listener) {
        MathGuards.requireNonBlank(topic, "topic");
        MathGuards.requireNonNull(listener, "listener");
        subscribers.computeIfAbsent(topic, k -> new CopyOnWriteArrayList<>()).add(listener);
    }

    public DiagnosticEvent publish(String topic, String message, Map<String, Double> metrics) {
        DiagnosticEvent event;
        List<Consumer<DiagnosticEvent>> listeners = new ArrayList<>();
        synchronized (this) {
            event = new DiagnosticEvent(nextSeq++, topic, message, metrics);
            history.add(event);
            List<Consumer<DiagnosticEvent>> exact = subscribers.get(topic);
            if (exact != null) {
                listeners.addAll(exact);
            }
            List<Consumer<DiagnosticEvent>> wildcard = subscribers.get("*");
            if (wildcard != null) {
                listeners.addAll(wildcard);
            }
        }
        for (Consumer<DiagnosticEvent> listener : listeners) {
            listener.accept(event);
        }
        return event;
    }

    public synchronized List<DiagnosticEvent> history() {
        return Collections.unmodifiableList(new ArrayList<>(history));
    }

    public synchronized List<DiagnosticEvent> historyForTopic(String topic) {
        List<DiagnosticEvent> out = new ArrayList<>();
        for (DiagnosticEvent e : history) {
            if (e.topic().equals(topic)) {
                out.add(e);
            }
        }
        return out;
    }

    public synchronized void clearHistory() {
        history.clear();
    }
}
