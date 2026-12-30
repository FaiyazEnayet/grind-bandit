package com.grindbandit.cli;

import com.grindbandit.calibration.CalibrationDiagnostics;
import com.grindbandit.calibration.CalibrationSummary;
import com.grindbandit.calibration.ReliabilityBin;
import com.grindbandit.calibration.WeightDiagnostics;
import com.grindbandit.io.JsonParser;
import com.grindbandit.io.JsonWriter;
import com.grindbandit.math.StableHash;
import com.grindbandit.model.LoggedRow;
import com.grindbandit.ope.EstimatorResult;
import com.grindbandit.ope.OpeEstimators;
import com.grindbandit.policies.SelectionProbabilities;
import com.grindbandit.policies.SoftmaxLinearPolicy;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Deterministic JSON-in / JSON-out bridge used by {@code scripts/verify_parity.py}
 * to assert exact numerical parity between the Java engine and Python modules.
 */
public final class ParityBridge {

    private ParityBridge() {
    }

    public static String runFromJsonFile(Path inputPath) throws IOException {
        String raw = Files.readString(inputPath, StandardCharsets.UTF_8);
        return runFromJson(raw);
    }

    @SuppressWarnings("unchecked")
    public static String runFromJson(String json) {
        Map<String, Object> req = JsonParser.parseObject(json);
        String task = JsonParser.asString(req.get("task"), "task");
        Map<String, Object> resp = switch (task) {
            case "calibration" -> runCalibration(req);
            case "ope_estimators" -> runOpeEstimators(req);
            case "softmax" -> runSoftmax(req);
            case "analytic_pair" -> runAnalyticPair(req);
            case "folds" -> runFolds(req);
            default -> throw new IllegalArgumentException("Unknown parity task: " + task);
        };
        return JsonWriter.stringify(resp);
    }

    private static Map<String, Object> runCalibration(Map<String, Object> req) {
        double[] probs = JsonParser.asDoubleArray(req.get("probs"), "probs");
        double[] outcomes = JsonParser.asDoubleArray(req.get("outcomes"), "outcomes");
        int nBins = req.containsKey("n_bins") ? JsonParser.asInt(req.get("n_bins"), "n_bins") : 10;
        double eps = req.containsKey("eps") ? JsonParser.asDouble(req.get("eps"), "eps") : 1e-12;

        CalibrationSummary cal = CalibrationDiagnostics.evaluateCalibration(probs, outcomes, nBins, eps);
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("n_samples", cal.nSamples());
        out.put("brier_score", cal.brierScore());
        out.put("log_loss", cal.logLoss());
        out.put("ece", cal.ece());
        out.put("mce", cal.mce());
        List<Map<String, Object>> bins = new ArrayList<>();
        for (ReliabilityBin b : cal.bins()) {
            Map<String, Object> bm = new LinkedHashMap<>();
            bm.put("bin_index", b.binIndex());
            bm.put("lower", b.lower());
            bm.put("upper", b.upper());
            bm.put("count", b.count());
            bm.put("mean_predicted", b.meanPredicted());
            bm.put("mean_observed", b.meanObserved());
            bm.put("abs_gap", b.absGap());
            bins.add(bm);
        }
        out.put("bins", bins);

        if (req.containsKey("weights")) {
            double[] weights = JsonParser.asDoubleArray(req.get("weights"), "weights");
            Double clipMax = req.get("clip_max") == null ? null : JsonParser.asDouble(req.get("clip_max"), "clip_max");
            WeightDiagnostics wd = CalibrationDiagnostics.diagnoseImportanceWeights(weights, clipMax);
            Map<String, Object> wm = new LinkedHashMap<>();
            wm.put("n_samples", wd.nSamples());
            wm.put("mean_weight", wd.meanWeight());
            wm.put("max_weight", wd.maxWeight());
            wm.put("effective_sample_size", wd.effectiveSampleSize());
            wm.put("ess_ratio", wd.essRatio());
            wm.put("clipped_fraction", wd.clippedFraction());
            out.put("weight_diagnostics", wm);
        }
        return out;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> runOpeEstimators(Map<String, Object> req) {
        List<Object> rawRows = (List<Object>) req.get("rows");
        List<LoggedRow> rows = new ArrayList<>(rawRows.size());
        for (Object item : rawRows) {
            Map<String, Object> r = (Map<String, Object>) item;
            rows.add(new LoggedRow(
                    r.get("attempt_id") == null ? null : String.valueOf(r.get("attempt_id")),
                    r.get("recommendation_id") == null ? null : String.valueOf(r.get("recommendation_id")),
                    String.valueOf(r.get("action")),
                    JsonParser.asDouble(r.get("logging_probability"), "logging_probability"),
                    JsonParser.asDouble(r.get("target_probability"), "target_probability"),
                    r.get("reward") == null ? null : JsonParser.asDouble(r.get("reward"), "reward"),
                    r.get("exposure_ts") == null ? null : JsonParser.asDouble(r.get("exposure_ts"), "exposure_ts"),
                    r.get("outcome_ts") == null ? null : JsonParser.asDouble(r.get("outcome_ts"), "outcome_ts")));
        }
        Map<String, Object> rawPolicy = (Map<String, Object>) req.get("target_probabilities");
        Map<String, Double> policy = new LinkedHashMap<>();
        for (Map.Entry<String, Object> e : rawPolicy.entrySet()) {
            policy.put(e.getKey(), JsonParser.asDouble(e.getValue(), "target_probabilities." + e.getKey()));
        }
        Double clip = req.get("propensity_clip") == null
                ? null
                : JsonParser.asDouble(req.get("propensity_clip"), "propensity_clip");
        int folds = req.containsKey("folds") ? JsonParser.asInt(req.get("folds"), "folds") : 5;

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("ips", estToMap(OpeEstimators.ips(rows, policy, clip)));
        out.put("snips", estToMap(OpeEstimators.snips(rows, policy, clip)));
        out.put("direct_method", estToMap(OpeEstimators.directMethod(rows, policy)));
        out.put("doubly_robust", estToMap(OpeEstimators.doublyRobust(rows, policy, clip, folds)));
        return out;
    }

    private static Map<String, Object> estToMap(EstimatorResult r) {
        Map<String, Object> m = new LinkedHashMap<>();
        m.put("value", r.value());
        m.put("standard_error", r.standardError());
        m.put("mc_bound", r.mcBound());
        m.put("ci95", r.hasConfidenceInterval() ? new double[] {r.ci95Low(), r.ci95High()} : null);
        m.put("clipped_rows", r.clippedRows());
        m.put("n_rows", r.nRows());
        m.put("estimand", r.estimand());
        return m;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> runSoftmax(Map<String, Object> req) {
        List<Object> rawCtxs = (List<Object>) req.get("contexts");
        List<double[]> ctxs = new ArrayList<>(rawCtxs.size());
        for (Object c : rawCtxs) {
            ctxs.add(JsonParser.asDoubleArray(c, "contexts[]"));
        }
        double[] theta = JsonParser.asDoubleArray(req.get("theta"), "theta");
        double temp = JsonParser.asDouble(req.get("temperature"), "temperature");
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("probabilities", SoftmaxLinearPolicy.probabilities(ctxs, theta, temp));
        return out;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> runAnalyticPair(Map<String, Object> req) {
        double[] mean = JsonParser.asDoubleArray(req.get("mean"), "mean");
        List<Object> rawCov = (List<Object>) req.get("cov");
        double[][] cov = new double[rawCov.size()][];
        for (int i = 0; i < rawCov.size(); i++) {
            cov[i] = JsonParser.asDoubleArray(rawCov.get(i), "cov[" + i + "]");
        }
        double[] x1 = JsonParser.asDoubleArray(req.get("x1"), "x1");
        double[] x2 = JsonParser.asDoubleArray(req.get("x2"), "x2");
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("probability", SelectionProbabilities.analyticPairProbability(mean, cov, x1, x2));
        return out;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> runFolds(Map<String, Object> req) {
        List<Object> rawIds = (List<Object>) req.get("attempt_ids");
        String[] ids = new String[rawIds.size()];
        for (int i = 0; i < rawIds.size(); i++) {
            ids[i] = String.valueOf(rawIds.get(i));
        }
        int folds = JsonParser.asInt(req.get("folds"), "folds");
        StableHash.FoldAssignment fa = StableHash.assignFolds(ids, folds);
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("folds", fa.folds());
        out.put("method", fa.method());
        return out;
    }
}
