package com.grindbandit;

import com.grindbandit.math.special.DiscreteTransforms;
import com.grindbandit.math.special.InterpolationSuite;
import com.grindbandit.math.special.NumericalIntegration;
import com.grindbandit.math.special.RootFinders;
import com.grindbandit.math.special.SpecialFunctions;

/**
 * Unit tests for com.grindbandit.math.special numerical routines.
 */
public final class SpecialMathTest {

    public static void runAll() {
        testSpecialFunctions();
        testNumericalIntegration();
        testRootFinders();
        testInterpolationSuite();
        testDiscreteTransforms();
    }

    private static void testSpecialFunctions() {
        TestAssert.assertNear(Math.log(24.0), SpecialFunctions.logGamma(5.0), 1e-10, "logGamma(5) = log(4!)");
        TestAssert.assertNear(Math.log(1.0 / 12.0), SpecialFunctions.logBeta(2.0, 3.0), 1e-10, "logBeta(2,3)");
        TestAssert.assertNear(0.5, SpecialFunctions.normalCdf(0.0), 1e-6, "Phi(0) = 0.5");
        TestAssert.assertNear(0.977249868, SpecialFunctions.normalCdf(2.0), 1e-5, "Phi(2)");
        TestAssert.assertNear(0.0, SpecialFunctions.erf(0.0), 1e-6, "erf(0) = 0");
    }

    private static void testNumericalIntegration() {
        double trap = NumericalIntegration.trapezoid(x -> x * x, 0.0, 1.0, 200);
        double simp = NumericalIntegration.simpson(x -> x * x, 0.0, 1.0, 20);
        double gl5 = NumericalIntegration.gaussLegendre5(x -> x * x, 0.0, 1.0, 2);
        TestAssert.assertNear(1.0 / 3.0, trap, 1e-4, "Trapezoid x^2");
        TestAssert.assertNear(1.0 / 3.0, simp, 1e-12, "Simpson exact for quadratic");
        TestAssert.assertNear(1.0 / 3.0, gl5, 1e-12, "GL5 exact for quadratic");
    }

    private static void testRootFinders() {
        double r1 = RootFinders.bisection(x -> x * x - 2.0, 1.0, 2.0, 1e-10, 100);
        double r2 = RootFinders.secant(x -> x * x - 2.0, 1.0, 2.0, 1e-10, 100);
        double r3 = RootFinders.newton(x -> x * x - 2.0, x -> 2.0 * x, 1.5, 1e-10, 100);
        TestAssert.assertNear(Math.sqrt(2.0), r1, 1e-9, "Bisection sqrt(2)");
        TestAssert.assertNear(Math.sqrt(2.0), r2, 1e-9, "Secant sqrt(2)");
        TestAssert.assertNear(Math.sqrt(2.0), r3, 1e-9, "Newton sqrt(2)");
    }

    private static void testInterpolationSuite() {
        double[] xs = {0.0, 1.0, 2.0, 3.0};
        double[] ys = {0.0, 1.0, 4.0, 9.0};
        TestAssert.assertNear(2.5, InterpolationSuite.linear(xs, ys, 1.5), 1e-12, "Linear interp");
        TestAssert.assertNear(2.25, InterpolationSuite.lagrange(xs, ys, 1.5), 1e-12, "Lagrange exact quadratic");
        InterpolationSuite.CubicSpline spline = InterpolationSuite.naturalSpline(xs, ys);
        TestAssert.assertNear(4.0, spline.evaluate(2.0), 1e-12, "Spline matches knot");
    }

    private static void testDiscreteTransforms() {
        double[] re = {1.0, 2.0, 3.0, 4.0};
        double[] im = {0.0, 0.0, 0.0, 0.0};
        DiscreteTransforms.fft(re, im, false);
        DiscreteTransforms.fft(re, im, true);
        TestAssert.assertNear(1.0, re[0], 1e-12, "FFT round-trip [0]");
        TestAssert.assertNear(4.0, re[3], 1e-12, "FFT round-trip [3]");
        double[] power = DiscreteTransforms.powerSpectrum(new double[]{1.0, 0.0, -1.0, 0.0});
        TestAssert.assertTrue(power[1] > power[0], "Peak at Nyquist/2 bin");
    }
}
