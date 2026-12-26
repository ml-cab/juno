/*
 * Created by Yevhen Soldatov
 * Initial implementation: 2026
 *
 * Copyright 2026 Dmytro Soloviov (soulaway)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package cab.ml.juno.node;

/**
 * Hardware backend for matrix-vector multiply: y[rows] = A[rows, cols] ×
 * x[cols].
 *
 * <p>
 * Separates the <em>compute substrate</em> (CPU threads, CUDA, Vulkan, …) from
 * the <em>transformer architecture</em> ({@link LlamaTransformerHandler},
 * {@link Phi3TransformerHandler}, …). Any transformer handler accepts a
 * {@code MatVecBackend} at construction time — swapping backends changes where
 * the arithmetic runs without touching the model logic.
 *
 * <p>
 * A is stored row-major: {@code A[r, c] = weights[r * cols + c]}.
 *
 * <p>
 * Implementations:
 * <ul>
 * <li>{@link CpuMatVec} — rows split across the {@code --threads} worker pool
 * ({@link CpuThreads}); used on CPU-only nodes and as the reference
 * implementation in tests.
 * <li>{@link CudaMatVec} — {@code cublasSgemv_v2} via JCublas2; used on
 * Nvidia GPU nodes (CUDA 12.x).
 * </ul>
 *
 * <p>
 * Contract:
 * <ul>
 * <li>A and x are not mutated.
 * <li>Returns a new {@code float[]} of length {@code rows}.
 * <li>Throws {@link IllegalArgumentException} if dimensions are inconsistent.
 * <li>Thread-safe: implementations may be called concurrently for different
 * requests. {@link CudaMatVec} uses per-thread device scratch and CUDA streams while
 * serializing cuBLAS work on a shared {@link GpuContext} lock.
 * </ul>
 */
public interface MatVec {

	/**
	 * Compute y = A * x.
	 *
	 * @param A    weight matrix, row-major, length rows * cols
	 * @param x    input vector, length cols
	 * @param rows number of output elements
	 * @param cols number of input elements (inner dimension)
	 * @return new float[rows] — the result vector
	 */
	float[] sgemv(float[] A, float[] x, int rows, int cols);

	/**
     * Compute y = A * x with {@code A} already on the device (see
     * {@link DeviceFloatMatrix}).
     *
     * @throws UnsupportedOperationException for backends that only support host
     *                                       weights (e.g. {@link CpuMatVec})
     */
    default float[] sgemv(DeviceFloatMatrix A, float[] x) {
        throw new UnsupportedOperationException(
            "device-resident weights are not supported by this GpuMatVec implementation");
    }

    /**
     * Compute y = A * x with {@code A} in FP16 on the device ({@link DeviceHalfMatrix}).
     *
     * @throws UnsupportedOperationException for backends that only support host weights
     */
    default float[] sgemv(DeviceHalfMatrix A, float[] x) {
        throw new UnsupportedOperationException(
                "FP16 device-resident weights are not supported by this MatVec implementation");
    }

    /**
     * Compute y = A * x with packed {@code A} (any {@link DeviceQ4KMatrix} format) already on the device
     * ({@link DeviceQ4KMatrix}).
     *
     * @throws UnsupportedOperationException for backends without fused Q4_K kernels
     */
    default float[] sgemv(DeviceQ4KMatrix A, float[] x) {
        throw new UnsupportedOperationException(
                "Q4_K device-resident weights are not supported by this MatVec implementation");
    }

    /**
     * {@link #sgemv(float[], float[], int, int)} into a caller-provided {@code out[0, rows)},
     * bit-identical to it. The default copies from the allocating form; a backend that can
     * write in place overrides it.
     */
    default void sgemvInto(float[] A, float[] x, float[] out, int rows, int cols) {
        System.arraycopy(sgemv(A, x, rows, cols), 0, out, 0, rows);
    }

    /** {@link #sgemv(DeviceFloatMatrix, float[])} into {@code out[0, A.rows())}; same contract. */
    default void sgemvInto(DeviceFloatMatrix A, float[] x, float[] out) {
        float[] y = sgemv(A, x);
        System.arraycopy(y, 0, out, 0, y.length);
    }

    /** {@link #sgemv(DeviceHalfMatrix, float[])} into {@code out[0, A.rows())}; same contract. */
    default void sgemvInto(DeviceHalfMatrix A, float[] x, float[] out) {
        float[] y = sgemv(A, x);
        System.arraycopy(y, 0, out, 0, y.length);
    }

    /** {@link #sgemv(DeviceQ4KMatrix, float[])} into {@code out[0, A.rows())}; same contract. */
    default void sgemvInto(DeviceQ4KMatrix A, float[] x, float[] out) {
        float[] y = sgemv(A, x);
        System.arraycopy(y, 0, out, 0, y.length);
    }

    /**
     * Several device-resident GEMVs that share the same host activation {@code x}
     * (e.g. Q/K/V or gate/up). Default: serial {@link #sgemv} calls.
     *
     * <p>GPU backends should upload {@code x} once and coalesce device synchronisation
     * across the group. All matrices must have {@code cols == x.length}.
     */
    default float[][] sgemvSameX(DeviceHalfMatrix[] weights, float[] x) {
        float[][] y = new float[weights.length][];
        for (int i = 0; i < weights.length; i++)
            y[i] = sgemv(weights[i], x);
        return y;
    }

    /** FP32-resident variant of {@link #sgemvSameX(DeviceHalfMatrix[], float[])}. */
    default float[][] sgemvSameX(DeviceFloatMatrix[] weights, float[] x) {
        float[][] y = new float[weights.length][];
        for (int i = 0; i < weights.length; i++)
            y[i] = sgemv(weights[i], x);
        return y;
    }

    /** Q4_K-resident variant of {@link #sgemvSameX(DeviceHalfMatrix[], float[])}. */
    default float[][] sgemvSameX(DeviceQ4KMatrix[] weights, float[] x) {
        float[][] y = new float[weights.length][];
        for (int i = 0; i < weights.length; i++)
            y[i] = sgemv(weights[i], x);
        return y;
    }

    /**
     * Compute Y = A * X for a batch of B input columns in one call.
     * A: [rows, cols] row-major (unchanged from sgemv). X: [B][cols].
     * Returns Y: [B][rows].
     *
     * <p>Weight-stationary default: implementations that override this should load
     * each weight row once and multiply it against all B columns before advancing
     * to the next row, maximising weight reuse — the actual performance win over
     * calling {@link #sgemv} B times, which re-streams the full weight matrix from
     * memory B times.
     *
     * <p>Default (correctness-preserving): B calls to {@link #sgemv}. Every existing
     * {@link MatVec} implementation is correct by construction; only
     * {@link CpuMatVec} overrides for speed.
     *
     * @param A    weight matrix, row-major, length rows * cols
     * @param X    batch of input vectors, X[b] has length cols
     * @param rows number of output elements per vector
     * @param cols number of input elements (inner dimension)
     * @return Y[b] = A * X[b] for each b in 0..X.length
     */
    default float[][] sgemm(float[] A, float[][] X, int rows, int cols) {
        float[][] Y = new float[X.length][];
        for (int b = 0; b < X.length; b++) Y[b] = sgemv(A, X[b], rows, cols);
        return Y;
    }

    /**
     * Compute Y = A * X with {@code A} already on the device as FP32
     * ({@link DeviceFloatMatrix}).
     *
     * <p>Default: B calls to {@link #sgemv(DeviceFloatMatrix, float[])}. GPU backends
     * may override with a single batched BLAS SGEMM call.
     */
    default float[][] sgemm(DeviceFloatMatrix A, float[][] X) {
        float[][] Y = new float[X.length][];
        for (int b = 0; b < X.length; b++) Y[b] = sgemv(A, X[b]);
        return Y;
    }

    /**
     * Compute Y = A * X with {@code A} in FP16 on the device
     * ({@link DeviceHalfMatrix}).
     *
     * <p>Default: B calls to {@link #sgemv(DeviceHalfMatrix, float[])}. GPU backends
     * may override with a single batched BLAS SGEMM call.
     */
    default float[][] sgemm(DeviceHalfMatrix A, float[][] X) {
        float[][] Y = new float[X.length][];
        for (int b = 0; b < X.length; b++) Y[b] = sgemv(A, X[b]);
        return Y;
    }

    /**
     * Compute Y = A * X with packed {@code A} (any {@link DeviceQ4KMatrix} format) on the device.
     *
     * <p>Default: B serial {@link #sgemv(DeviceQ4KMatrix, float[])} calls.
     */
    default float[][] sgemm(DeviceQ4KMatrix A, float[][] X) {
        float[][] Y = new float[X.length][];
        for (int b = 0; b < X.length; b++) Y[b] = sgemv(A, X[b]);
        return Y;
    }

    // ── Non-allocating batched form ──────────────────────────────────────────
    //
    // Contract, for every overload below:
    //  - writes A * X[b] into Y[b][0, rows) for every b < X.length, where rows is
    //    the weight matrix's row count; Y[b] past rows is left untouched;
    //  - Y.length >= X.length and every Y[b] is at least rows long, or the call
    //    throws IllegalArgumentException before computing anything;
    //  - no Y[b] may be one of the X rows;
    //  - the result is bit-identical to the allocating sgemm on the same backend.
    //
    // The defaults copy from the allocating form, so every backend is correct
    // without overriding them. A backend that overrides one makes its allocating
    // form allocate Y and delegate here instead, so the two cannot drift.

    /** {@link #sgemm(float[], float[][], int, int)} into caller-supplied rows. */
    default void sgemmInto(float[] A, float[][] X, float[][] Y, int rows, int cols) {
        SgemmOutput.require(X, Y, rows);
        SgemmOutput.copy(sgemm(A, X, rows, cols), Y, rows);
    }

    /** {@link #sgemm(DeviceFloatMatrix, float[][])} into caller-supplied rows. */
    default void sgemmInto(DeviceFloatMatrix A, float[][] X, float[][] Y) {
        SgemmOutput.require(X, Y, A.rows());
        SgemmOutput.copy(sgemm(A, X), Y, A.rows());
    }

    /** {@link #sgemm(DeviceHalfMatrix, float[][])} into caller-supplied rows. */
    default void sgemmInto(DeviceHalfMatrix A, float[][] X, float[][] Y) {
        SgemmOutput.require(X, Y, A.rows());
        SgemmOutput.copy(sgemm(A, X), Y, A.rows());
    }

    /**
     * {@link #sgemm(DeviceQ4KMatrix, float[][])} for one decode step of several requests:
     * where a backend has one, a kernel whose rows are bit for bit single-request GEMVs at any
     * batch width, so a request's reply does not depend on what it is batched with.
     */
    default float[][] sgemmDecode(DeviceQ4KMatrix A, float[][] X) {
        return sgemm(A, X);
    }

    /** {@link #sgemm(DeviceQ4KMatrix, float[][])} into caller-supplied rows. */
    default void sgemmInto(DeviceQ4KMatrix A, float[][] X, float[][] Y) {
        SgemmOutput.require(X, Y, A.rows());
        SgemmOutput.copy(sgemm(A, X), Y, A.rows());
    }
}