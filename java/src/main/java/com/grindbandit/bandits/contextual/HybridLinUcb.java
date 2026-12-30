package com.grindbandit.bandits.contextual;

import com.grindbandit.linalg.DenseMatrix;
import com.grindbandit.linalg.DenseVector;

/**
 * Hybrid LinUCB with shared global parameters across arms and disjoint
 * per-arm linear parameters (Li et al., 2010).
 */
public final class HybridLinUcb {

    private final int numArms;
    private final int sharedDim;
    private final int armDim;
    private final double alpha;

    private DenseMatrix A0;
    private double[] b0;
    private final DenseMatrix[] A;
    private final DenseMatrix[] B;
    private final double[][] b;

    public HybridLinUcb(int numArms, int sharedDim, int armDim, double alpha, double lambda) {
        this.numArms = numArms;
        this.sharedDim = sharedDim;
        this.armDim = armDim;
        this.alpha = alpha;

        this.A0 = DenseMatrix.identity(sharedDim).scale(lambda);
        this.b0 = new double[sharedDim];
        this.A = new DenseMatrix[numArms];
        this.B = new DenseMatrix[numArms];
        this.b = new double[numArms][armDim];

        for (int a = 0; a < numArms; a++) {
            this.A[a] = DenseMatrix.identity(armDim).scale(lambda);
            this.B[a] = DenseMatrix.zeros(armDim, sharedDim);
        }
    }

    public int selectArm(double[][] sharedFeatures, double[][] armFeatures) {
        DenseMatrix A0Inv = A0.inverse();
        double[] betaHat = mul(A0Inv, b0);

        int bestArm = 0;
        double bestUcb = Double.NEGATIVE_INFINITY;

        for (int a = 0; a < numArms; a++) {
            double ucb = scoreArm(a, sharedFeatures[a], armFeatures[a], A0Inv, betaHat);
            if (ucb > bestUcb) {
                bestUcb = ucb;
                bestArm = a;
            }
        }
        return bestArm;
    }

    public double scoreArm(
            int arm, double[] z, double[] x, DenseMatrix A0Inv, double[] betaHat) {
        DenseMatrix AaInv = A[arm].inverse();
        DenseMatrix Ba = B[arm];
        double[] BaBeta = mul(Ba, betaHat);
        double[] diff = new double[armDim];
        for (int i = 0; i < armDim; i++) {
            diff[i] = b[arm][i] - BaBeta[i];
        }
        double[] thetaHat = mul(AaInv, diff);

        double mean = dot(z, betaHat) + dot(x, thetaHat);
        double[] A0InvZ = mul(A0Inv, z);
        double[] AaInvX = mul(AaInv, x);
        double[] BaA0InvZ = mul(Ba, A0InvZ);
        double[] AaInvBaA0InvZ = mul(AaInv, BaA0InvZ);
        double[] BaT_AaInvX = mul(Ba.transpose(), AaInvX);
        double[] A0Inv_BaT_AaInvX = mul(A0Inv, BaT_AaInvX);

        double s = dot(z, A0InvZ)
                - 2.0 * dot(z, A0Inv_BaT_AaInvX)
                + dot(x, AaInvX)
                + dot(x, AaInvBaA0InvZ);
        return mean + alpha * Math.sqrt(Math.max(0.0, s));
    }

    public void update(int arm, double[] z, double[] x, double reward) {
        DenseMatrix AaInv = A[arm].inverse();
        DenseMatrix Ba = B[arm];
        DenseMatrix BaT = Ba.transpose();
        DenseMatrix BaTAaInv = BaT.multiply(AaInv);

        A0 = A0.add(BaTAaInv.multiply(Ba));
        double[] BaTAaInvB = mul(BaTAaInv, b[arm]);
        for (int i = 0; i < sharedDim; i++) {
            b0[i] += BaTAaInvB[i];
        }

        A[arm] = A[arm].add(outer(x, x));
        B[arm] = B[arm].add(outer(x, z));
        for (int i = 0; i < armDim; i++) {
            b[arm][i] += reward * x[i];
        }

        DenseMatrix newAaInv = A[arm].inverse();
        DenseMatrix newBa = B[arm];
        DenseMatrix newBaT = newBa.transpose();
        DenseMatrix newBaTAaInv = newBaT.multiply(newAaInv);

        A0 = A0.add(outer(z, z)).sub(newBaTAaInv.multiply(newBa));
        double[] sub = mul(newBaTAaInv, b[arm]);
        for (int i = 0; i < sharedDim; i++) {
            b0[i] += reward * z[i] - sub[i];
        }
    }

    public double[] getSharedEstimate() {
        return mul(A0.inverse(), b0);
    }

    private static double[] mul(DenseMatrix m, double[] v) {
        return m.multiply(DenseVector.wrapCopy(v)).toArray();
    }

    private static DenseMatrix outer(double[] u, double[] v) {
        double[][] data = new double[u.length][v.length];
        for (int i = 0; i < u.length; i++) {
            for (int j = 0; j < v.length; j++) {
                data[i][j] = u[i] * v[j];
            }
        }
        return DenseMatrix.fromArray(data);
    }

    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            s += a[i] * b[i];
        }
        return s;
    }
}
