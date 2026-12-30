package com.grindbandit.storage;

import com.grindbandit.math.MathGuards;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;

/**
 * Compact big-endian binary codec for deterministic serialization of vectors,
 * matrices, and integer index arrays without external dependencies.
 */
public final class BinaryCodec {

    private static final int MAGIC = 0x47424E44; // "GBND"
    private static final int VERSION = 1;

    private BinaryCodec() {
    }

    public static byte[] encodeVector(double[] vector) {
        MathGuards.requireNonNull(vector, "vector");
        try {
            ByteArrayOutputStream bos = new ByteArrayOutputStream(16 + vector.length * 8);
            DataOutputStream dos = new DataOutputStream(bos);
            dos.writeInt(MAGIC);
            dos.writeInt(VERSION);
            dos.writeByte(1); // type = vector
            dos.writeInt(vector.length);
            for (double v : vector) {
                dos.writeDouble(v);
            }
            dos.flush();
            return bos.toByteArray();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to encode vector", e);
        }
    }

    public static double[] decodeVector(byte[] bytes) {
        MathGuards.requireNonNull(bytes, "bytes");
        try {
            DataInputStream dis = new DataInputStream(new ByteArrayInputStream(bytes));
            verifyHeader(dis, (byte) 1);
            int len = dis.readInt();
            if (len < 0) {
                throw new IllegalArgumentException("Negative vector length: " + len);
            }
            double[] out = new double[len];
            for (int i = 0; i < len; i++) {
                out[i] = dis.readDouble();
            }
            return out;
        } catch (IOException e) {
            throw new IllegalArgumentException("Corrupt vector payload", e);
        }
    }

    public static byte[] encodeMatrix(double[][] matrix) {
        MathGuards.requireNonNull(matrix, "matrix");
        int rows = matrix.length;
        int cols = rows == 0 ? 0 : matrix[0].length;
        try {
            ByteArrayOutputStream bos = new ByteArrayOutputStream(20 + rows * cols * 8);
            DataOutputStream dos = new DataOutputStream(bos);
            dos.writeInt(MAGIC);
            dos.writeInt(VERSION);
            dos.writeByte(2); // type = matrix
            dos.writeInt(rows);
            dos.writeInt(cols);
            for (int r = 0; r < rows; r++) {
                if (matrix[r].length != cols) {
                    throw new IllegalArgumentException("Ragged matrix at row " + r);
                }
                for (int c = 0; c < cols; c++) {
                    dos.writeDouble(matrix[r][c]);
                }
            }
            dos.flush();
            return bos.toByteArray();
        } catch (IOException e) {
            throw new IllegalStateException("Failed to encode matrix", e);
        }
    }

    public static double[][] decodeMatrix(byte[] bytes) {
        MathGuards.requireNonNull(bytes, "bytes");
        try {
            DataInputStream dis = new DataInputStream(new ByteArrayInputStream(bytes));
            verifyHeader(dis, (byte) 2);
            int rows = dis.readInt();
            int cols = dis.readInt();
            if (rows < 0 || cols < 0) {
                throw new IllegalArgumentException("Negative matrix dimensions");
            }
            double[][] out = new double[rows][cols];
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < cols; c++) {
                    out[r][c] = dis.readDouble();
                }
            }
            return out;
        } catch (IOException e) {
            throw new IllegalArgumentException("Corrupt matrix payload", e);
        }
    }

    private static void verifyHeader(DataInputStream dis, byte expectedType) throws IOException {
        int magic = dis.readInt();
        if (magic != MAGIC) {
            throw new IllegalArgumentException("Invalid magic header: " + Integer.toHexString(magic));
        }
        int version = dis.readInt();
        if (version != VERSION) {
            throw new IllegalArgumentException("Unsupported codec version: " + version);
        }
        byte type = dis.readByte();
        if (type != expectedType) {
            throw new IllegalArgumentException("Payload type mismatch: expected " + expectedType + " got " + type);
        }
    }
}
