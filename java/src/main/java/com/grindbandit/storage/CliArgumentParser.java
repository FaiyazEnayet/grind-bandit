package com.grindbandit.storage;

import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Lightweight subcommand and flag parser for CLI tools with typed getters
 * and positional argument capture.
 */
public final class CliArgumentParser {

    private final String command;
    private final Map<String, String> options;
    private final List<String> positionals;

    private CliArgumentParser(String command, Map<String, String> options, List<String> positionals) {
        this.command = command;
        this.options = Collections.unmodifiableMap(options);
        this.positionals = Collections.unmodifiableList(positionals);
    }

    public static CliArgumentParser parse(String[] args) {
        String cmd = "";
        Map<String, String> opts = new LinkedHashMap<>();
        List<String> pos = new ArrayList<>();
        if (args == null || args.length == 0) {
            return new CliArgumentParser(cmd, opts, pos);
        }
        int start = 0;
        if (!args[0].startsWith("-")) {
            cmd = args[0];
            start = 1;
        }
        for (int i = start; i < args.length; i++) {
            String tok = args[i];
            if (tok.startsWith("--")) {
                String body = tok.substring(2);
                int eq = body.indexOf('=');
                if (eq > 0) {
                    opts.put(body.substring(0, eq), body.substring(eq + 1));
                } else if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                    opts.put(body, args[++i]);
                } else {
                    opts.put(body, "true");
                }
            } else {
                pos.add(tok);
            }
        }
        return new CliArgumentParser(cmd, opts, pos);
    }

    public String command() {
        return command;
    }

    public boolean hasFlag(String name) {
        return options.containsKey(name);
    }

    public String option(String name, String defaultValue) {
        return options.getOrDefault(name, defaultValue);
    }

    public int intOption(String name, int defaultValue) {
        String raw = options.get(name);
        return raw == null ? defaultValue : Integer.parseInt(raw);
    }

    public long longOption(String name, long defaultValue) {
        String raw = options.get(name);
        return raw == null ? defaultValue : Long.parseLong(raw);
    }

    public double doubleOption(String name, double defaultValue) {
        String raw = options.get(name);
        return raw == null ? defaultValue : Double.parseDouble(raw);
    }

    public List<String> positionals() {
        return positionals;
    }

    public Map<String, String> options() {
        return options;
    }
}
