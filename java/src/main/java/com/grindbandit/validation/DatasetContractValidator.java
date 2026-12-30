package com.grindbandit.validation;

import java.util.ArrayList;
import java.util.List;

/**
 * Validates logged contextual bandit datasets against contract invariants:
 * finite rewards, propensity positivity bounds, equal row lengths, and
 * non-empty action indices.
 */
public final class DatasetContractValidator {

    public static final class ValidationResult {
        public final boolean valid;
        public final List<String> errors;
        public final List<String> warnings;

        public ValidationResult(List<String> errors, List<String> warnings) {
            this.errors = errors;
            this.warnings = warnings;
            this.valid = errors.isEmpty();
        }
    }

    private DatasetContractValidator() {}

    public static ValidationResult validateBanditLog(
            int[] actions, double[] rewards, double[] propensities, int numArms, double minPropensity) {
        List<String> errors = new ArrayList<>();
        List<String> warnings = new ArrayList<>();
        int n = actions.length;
        if (rewards.length != n || propensities.length != n) {
            errors.add("Array lengths do not match: actions=" + n
                    + ", rewards=" + rewards.length + ", propensities=" + propensities.length);
            return new ValidationResult(errors, warnings);
        }
        if (n == 0) {
            warnings.add("Dataset is empty");
            return new ValidationResult(errors, warnings);
        }
        int lowProp = 0;
        for (int i = 0; i < n; i++) {
            if (actions[i] < 0 || actions[i] >= numArms) {
                errors.add("Invalid action index " + actions[i] + " at row " + i);
                if (errors.size() >= 10) break;
            }
            if (!Double.isFinite(rewards[i])) {
                errors.add("Non-finite reward at row " + i);
                if (errors.size() >= 10) break;
            }
            if (!Double.isFinite(propensities[i]) || propensities[i] <= 0.0 || propensities[i] > 1.0) {
                errors.add("Invalid propensity " + propensities[i] + " at row " + i);
                if (errors.size() >= 10) break;
            } else if (propensities[i] < minPropensity) {
                lowProp++;
            }
        }
        if (lowProp > 0) {
            warnings.add(lowProp + " rows have propensity below " + minPropensity);
        }
        return new ValidationResult(errors, warnings);
    }
}
