package com.grindbandit;

import com.grindbandit.linalg.DenseMatrix;
import com.grindbandit.linalg.DenseVector;
import com.grindbandit.linalg.EigenDecomposition;
import com.grindbandit.linalg.LuDecomposition;
import com.grindbandit.linalg.PcaReducer;
import com.grindbandit.linalg.QrDecomposition;
import com.grindbandit.linalg.RandomProjection;
import com.grindbandit.linalg.SparseMatrix;
import com.grindbandit.linalg.SparseVector;
import com.grindbandit.math.MatrixOps;

/**
 * Unit and numerical invariant tests for com.grindbandit.linalg.
 */
public final class LinalgTest {

    private LinalgTest() {
    }

    public static void runAll() {
        testDenseVector();
        testDenseMatrix();
        testLuDecomposition();
        testQrDecomposition();
        testSparseVectorAndMatrix();
        testEigenDecomposition();
        testPcaAndRandomProjection();
    }

    private static void testDenseVector() {
        DenseVector a = DenseVector.of(3.0, 4.0);
        DenseVector b = DenseVector.of(1.0, 2.0);
        TestAssert.assertNear(5.0, a.norm2(), 1e-12, "norm2");
        TestAssert.assertNear(7.0, a.norm1(), 1e-12, "norm1");
        TestAssert.assertNear(11.0, a.dot(b), 1e-12, "dot");
        TestAssert.assertNear(1.0, a.cosineSimilarity(a), 1e-12, "self cosine=1");
        TestAssert.assertNear(1.0, a.normalize().norm2(), 1e-12, "normalized norm2=1");
        TestAssert.assertEquals(4, a.concat(b).size(), "concat size");
    }

    private static void testDenseMatrix() {
        DenseMatrix m = DenseMatrix.fromArray(new double[][]{{2.0, 1.0}, {1.0, 3.0}});
        TestAssert.assertTrue(m.isSquare(), "square");
        TestAssert.assertTrue(m.isSymmetric(1e-12), "symmetric");
        DenseMatrix inv = m.inverse();
        DenseMatrix prod = m.multiply(inv);
        TestAssert.assertNear(0.0, MatrixOps.maxAbsDiff(prod.toArray(), MatrixOps.identity(2)), 1e-11, "A * A^-1 = I");
        DenseVector b = DenseVector.of(5.0, 7.0);
        DenseVector x = m.solve(b);
        TestAssert.assertTrue(m.multiply(x).approxEquals(b, 1e-11), "solve Ax=b");
    }

    private static void testLuDecomposition() {
        double[][] a = {{2.0, 1.0, 1.0}, {4.0, -6.0, 0.0}, {-2.0, 7.0, 2.0}};
        LuDecomposition lu = new LuDecomposition(a);
        TestAssert.assertTrue(lu.isNonSingular(), "non-singular");
        TestAssert.assertNear(-16.0, lu.determinant(), 1e-10, "det=-16");
        double[] b = {5.0, -2.0, 9.0};
        double[] x = lu.solve(b);
        TestAssert.assertArrayNear(new double[]{1.0, 1.0, 2.0}, x, 1e-11, "LU exact solve");
        double[][] inv = lu.inverse();
        TestAssert.assertNear(0.0, MatrixOps.maxAbsDiff(MatrixOps.matMul(a, inv), MatrixOps.identity(3)), 1e-11, "LU inv");
    }

    private static void testQrDecomposition() {
        double[][] a = {{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}, {1.0, 3.0}};
        QrDecomposition qr = new QrDecomposition(a);
        TestAssert.assertTrue(qr.isFullRank(), "full rank");
        double[][] q = qr.getQ();
        double[][] qtq = MatrixOps.matMul(MatrixOps.transpose(q), q);
        TestAssert.assertNear(0.0, MatrixOps.maxAbsDiff(qtq, MatrixOps.identity(2)), 1e-11, "Q orthonormal");
        double[][] rec = MatrixOps.matMul(q, qr.getR());
        TestAssert.assertNear(0.0, MatrixOps.maxAbsDiff(a, rec), 1e-11, "QR = A");
        double[] sol = qr.solve(new double[]{1.0, 3.0, 5.0, 7.0});
        TestAssert.assertArrayNear(new double[]{1.0, 2.0}, sol, 1e-11, "QR least squares");
    }

    private static void testSparseVectorAndMatrix() {
        SparseVector sv1 = SparseVector.fromDense(new double[]{0.0, 2.0, 0.0, 5.0}, 1e-12);
        SparseVector sv2 = SparseVector.fromDense(new double[]{3.0, 4.0, 0.0, 1.0}, 1e-12);
        TestAssert.assertEquals(2, sv1.nnz(), "nnz=2");
        TestAssert.assertNear(13.0, sv1.dot(sv2), 1e-12, "sparse-sparse dot");
        TestAssert.assertNear(13.0, sv1.dot(sv2.toDense()), 1e-12, "sparse-dense dot");

        double[][] dense = {{1.0, 0.0, 2.0}, {0.0, 3.0, 0.0}, {4.0, 0.0, 5.0}};
        SparseMatrix sm = SparseMatrix.fromDense(dense, 1e-12);
        TestAssert.assertEquals(5, sm.nnz(), "csr nnz=5");
        double[] x = {1.0, 2.0, 3.0};
        TestAssert.assertArrayNear(MatrixOps.matVec(dense, x), sm.multiply(x), 1e-12, "csr matvec");
        TestAssert.assertArrayNear(MatrixOps.transposeMatVec(dense, x), sm.transposeMultiply(x), 1e-12, "csr tmatvec");
    }

    private static void testEigenDecomposition() {
        double[][] sym = {{3.0, 1.0}, {1.0, 3.0}};
        EigenDecomposition eig = new EigenDecomposition(sym);
        TestAssert.assertArrayNear(new double[]{4.0, 2.0}, eig.eigenvalues(), 1e-10, "eigenvalues 4, 2");
        TestAssert.assertNear(2.0, eig.conditionNumber(), 1e-10, "cond=2");
        double[][] v = eig.eigenvectors();
        double[][] vtv = MatrixOps.matMul(MatrixOps.transpose(v), v);
        TestAssert.assertNear(0.0, MatrixOps.maxAbsDiff(vtv, MatrixOps.identity(2)), 1e-10, "eigenvectors orthonormal");
    }

    private static void testPcaAndRandomProjection() {
        double[][] data = {
            {1.0, 2.0, 3.0},
            {2.0, 4.0, 6.0},
            {3.0, 6.0, 9.0},
            {4.0, 8.0, 12.0}
        };
        PcaReducer pca = new PcaReducer(1).fit(data);
        TestAssert.assertTrue(pca.explainedVarianceRatio()[0] > 0.99, "collinear data PC1 ~ 100%");
        double[] z = pca.transformRow(data[1]);
        double[] rec = pca.inverseTransformRow(z);
        TestAssert.assertArrayNear(data[1], rec, 1e-8, "pca exact reconstruction");

        RandomProjection rp = new RandomProjection(10, 4, 42L);
        TestAssert.assertEquals(4, rp.transformRow(new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}).length, "jl dim");
        TestAssert.assertTrue(RandomProjection.johnsonLindenstraussMinDim(1000, 0.2) > 10, "jl bound positive");
    }
}
