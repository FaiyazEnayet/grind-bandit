package com.grindbandit.io;

import com.grindbandit.calibration.ReliabilityBin;
import com.grindbandit.sim.ExperimentSweepRunner;
import com.grindbandit.sim.SimulationRunner;
import java.util.List;
import java.util.Locale;

/**
 * RFC 4180 CSV exporter for sweep summaries, simulation traces, and
 * calibration reliability diagrams.
 */
public final class CsvWriter {

    private CsvWriter() {
    }

    public static String escape(String value) {
        if (value == null) {
            return "";
        }
        boolean needsQuotes = value.indexOf(',') >= 0
                || value.indexOf('"') >= 0
                || value.indexOf('\n') >= 0
                || value.indexOf('\r') >= 0;
        if (!needsQuotes) {
            return value;
        }
        return "\"" + value.replace("\"", "\"\"") + "\"";
    }

    public static String sweepSummaryCsv(List<ExperimentSweepRunner.PolicyAggregate> rows) {
        StringBuilder sb = new StringBuilder();
        sb.append("policy,n_seeds,mean_total_reward,reward_se,mean_cumulative_regret,regret_se,");
        sb.append("mean_solve_rate,mean_final_true_skill,budget_overrun_fraction,elapsed_ms\n");
        for (ExperimentSweepRunner.PolicyAggregate r : rows) {
            sb.append(escape(r.policyName())).append(',')
                    .append(r.nSeeds()).append(',')
                    .append(fmt(r.meanTotalReward())).append(',')
                    .append(r.rewardSe() == null ? "" : fmt(r.rewardSe())).append(',')
                    .append(fmt(r.meanCumulativeRegret())).append(',')
                    .append(r.regretSe() == null ? "" : fmt(r.regretSe())).append(',')
                    .append(fmt(r.meanSolveRate())).append(',')
                    .append(fmt(r.meanFinalTrueSkill())).append(',')
                    .append(fmt(r.meanBudgetOverrunFraction())).append(',')
                    .append(String.format(Locale.US, "%.2f", r.elapsedMillis()))
                    .append('\n');
        }
        return sb.toString();
    }

    public static String traceCsv(List<SimulationRunner.StepTrace> trace) {
        StringBuilder sb = new StringBuilder();
        sb.append("step,problem_id,difficulty,solved,reward,regret,duration_minutes,");
        sb.append("cumulative_reward,cumulative_regret\n");
        for (SimulationRunner.StepTrace t : trace) {
            sb.append(t.step()).append(',')
                    .append(t.problemId()).append(',')
                    .append(escape(t.difficulty())).append(',')
                    .append(t.solved()).append(',')
                    .append(fmt(t.reward())).append(',')
                    .append(fmt(t.regret())).append(',')
                    .append(String.format(Locale.US, "%.2f", t.durationMinutes())).append(',')
                    .append(fmt(t.cumulativeReward())).append(',')
                    .append(fmt(t.cumulativeRegret()))
                    .append('\n');
        }
        return sb.toString();
    }

    public static String reliabilityBinsCsv(List<ReliabilityBin> bins) {
        StringBuilder sb = new StringBuilder();
        sb.append("bin_index,lower,upper,count,mean_predicted,mean_observed,abs_gap\n");
        for (ReliabilityBin b : bins) {
            sb.append(b.binIndex()).append(',')
                    .append(fmt(b.lower())).append(',')
                    .append(fmt(b.upper())).append(',')
                    .append(b.count()).append(',')
                    .append(fmt(b.meanPredicted())).append(',')
                    .append(fmt(b.meanObserved())).append(',')
                    .append(fmt(b.absGap()))
                    .append('\n');
        }
        return sb.toString();
    }

    private static String fmt(double value) {
        return String.format(Locale.US, "%.8f", value);
    }
}
