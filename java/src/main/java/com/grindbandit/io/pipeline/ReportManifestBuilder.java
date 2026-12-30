package com.grindbandit.io.pipeline;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Builds deterministic experiment artifact manifests with SHA-256 checksums,
 * metadata tags, and reproducible JSON export.
 */
public final class ReportManifestBuilder {

    public static final class ArtifactEntry {
        public final String logicalName;
        public final String relativePath;
        public final String contentType;
        public final long byteSize;
        public final String sha256Hex;

        public ArtifactEntry(
                String logicalName,
                String relativePath,
                String contentType,
                long byteSize,
                String sha256Hex) {
            this.logicalName = logicalName;
            this.relativePath = relativePath;
            this.contentType = contentType;
            this.byteSize = byteSize;
            this.sha256Hex = sha256Hex;
        }
    }

    private final String runId;
    private final long seed;
    private final Map<String, String> tags = new LinkedHashMap<>();
    private final List<ArtifactEntry> artifacts = new ArrayList<>();

    public ReportManifestBuilder(String runId, long seed) {
        if (runId == null || runId.isEmpty()) {
            throw new IllegalArgumentException("runId must be non-empty");
        }
        this.runId = runId;
        this.seed = seed;
    }

    public ReportManifestBuilder addTag(String key, String value) {
        if (key != null && !key.isEmpty() && value != null) {
            tags.put(key, value);
        }
        return this;
    }

    public ReportManifestBuilder addArtifact(
            String logicalName, String relativePath, String contentType, byte[] content) {
        String digest = sha256(content);
        artifacts.add(new ArtifactEntry(logicalName, relativePath, contentType, content.length, digest));
        return this;
    }

    public ReportManifestBuilder addTextArtifact(
            String logicalName, String relativePath, String contentType, String text) {
        return addArtifact(logicalName, relativePath, contentType,
                text.getBytes(StandardCharsets.UTF_8));
    }

    public List<ArtifactEntry> getArtifacts() {
        return Collections.unmodifiableList(artifacts);
    }

    public String toJson() {
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"run_id\": \"").append(escape(runId)).append("\",\n");
        sb.append("  \"seed\": ").append(seed).append(",\n");
        sb.append("  \"tags\": {");
        int ti = 0;
        for (Map.Entry<String, String> e : tags.entrySet()) {
            if (ti++ > 0) sb.append(", ");
            sb.append('"').append(escape(e.getKey())).append("\": \"")
                    .append(escape(e.getValue())).append('"');
        }
        sb.append("},\n");
        sb.append("  \"artifacts\": [\n");
        for (int i = 0; i < artifacts.size(); i++) {
            ArtifactEntry a = artifacts.get(i);
            sb.append("    {\"name\": \"").append(escape(a.logicalName))
                    .append("\", \"path\": \"").append(escape(a.relativePath))
                    .append("\", \"content_type\": \"").append(escape(a.contentType))
                    .append("\", \"bytes\": ").append(a.byteSize)
                    .append(", \"sha256\": \"").append(a.sha256Hex).append("\"}");
            if (i < artifacts.size() - 1) sb.append(',');
            sb.append('\n');
        }
        sb.append("  ]\n");
        sb.append("}\n");
        return sb.toString();
    }

    public static String sha256(byte[] data) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] hash = md.digest(data);
            StringBuilder hex = new StringBuilder(hash.length * 2);
            for (byte b : hash) {
                hex.append(String.format("%02x", b));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    private static String escape(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"");
    }
}
