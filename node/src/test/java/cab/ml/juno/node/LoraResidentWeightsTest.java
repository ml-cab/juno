package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import java.util.concurrent.atomic.AtomicBoolean;
import java.util.logging.Logger;

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

@DisplayName("LoraResidentWeights")
class LoraResidentWeightsTest {

	private String originalDevice;

	@BeforeEach
	void saveDevice() {
		originalDevice = System.getProperty("juno.lora.train.device");
		LoraTrainNotices.clear();
	}

	@AfterEach
	void restoreDevice() {
		LoraTrainNotices.clear();
		if (originalDevice == null)
			System.clearProperty("juno.lora.train.device");
		else
			System.setProperty("juno.lora.train.device", originalDevice);
	}

	@Test
	@DisplayName("microbatchSize defaults to 8 and rejects values below 1")
	void microbatchSize_default() {
		String prev = System.getProperty("juno.lora.microbatch");
		try {
			System.clearProperty("juno.lora.microbatch");
			assertThat(LoraResidentWeights.microbatchSize()).isEqualTo(8);
			System.setProperty("juno.lora.microbatch", "1");
			assertThat(LoraResidentWeights.microbatchSize()).isEqualTo(1);
			System.setProperty("juno.lora.microbatch", "0");
			assertThat(LoraResidentWeights.microbatchSize()).isEqualTo(1);
		} finally {
			if (prev == null)
				System.clearProperty("juno.lora.microbatch");
			else
				System.setProperty("juno.lora.microbatch", prev);
		}
	}

	@Test
	@DisplayName("playback expands to FP16 at the default microbatch, training and an explicit --lora-microbatch 8 to FP32")
	void expandedBytes_playbackIsFp16() {
		String play = System.getProperty(LoraMmqPolicy.PLAY_PATH_PROPERTY), microbatch = System.getProperty(LoraMicrobatch.PROPERTY);
		try {
			System.clearProperty(LoraMicrobatch.PROPERTY);
			System.clearProperty(LoraMmqPolicy.PLAY_PATH_PROPERTY);
			assertThat(LoraResidentWeights.expandedBytes(true)).as("training").isEqualTo(4);
			System.setProperty(LoraMmqPolicy.PLAY_PATH_PROPERTY, "adapter.lora");
			assertThat(LoraResidentWeights.expandedBytes(true)).as("playback").isEqualTo(2);
			assertThat(LoraResidentWeights.expandedBytes(false)).as("a backend without FP16 kernels").isEqualTo(4);
			System.setProperty(LoraMicrobatch.PROPERTY, "8");
			assertThat(LoraResidentWeights.expandedBytes(true)).as("--lora-microbatch 8").isEqualTo(4);
		} finally {
			restore(LoraMmqPolicy.PLAY_PATH_PROPERTY, play);
			restore(LoraMicrobatch.PROPERTY, microbatch);
		}
	}

	private static void restore(String key, String value) {
		if (value == null)
			System.clearProperty(key);
		else
			System.setProperty(key, value);
	}

	@Test
	@DisplayName("closeArray is null-safe and closes non-null entries")
	void closeArray_nullSafe() {
		LoraResidentWeights.closeArray(null);
		LoraResidentWeights.closeArray(new ResidentWeightMatrix[0]);
		LoraResidentWeights.closeArray(new ResidentWeightMatrix[] { null });
	}

	@Test
	@DisplayName("closeQ4Array is null-safe")
	void closeQ4Array_nullSafe() {
		LoraResidentWeights.closeQ4Array(null);
		LoraResidentWeights.closeQ4Array(new ResidentQ4KWeight[0]);
		LoraResidentWeights.closeQ4Array(new ResidentQ4KWeight[] { null });
		LoraResidentWeights.closeQuietly((ResidentQ4KWeight) null);
	}

	@Test
	@DisplayName("UploadSlot closeQuietly is null-safe for both arms")
	void uploadSlot_closeQuietly() {
		LoraResidentWeights.UploadSlot.fp(null).closeQuietly();
		LoraResidentWeights.UploadSlot.q4(null).closeQuietly();
	}

	@Test
	@DisplayName("matVec prefers CPU when q4 and fp are null")
	void matVec_cpu_whenNoResident() {
		int rows = 32;
		int cols = 256;
		float[] host = new float[rows * cols];
		for (int i = 0; i < host.length; i++)
			host[i] = ((i % 17) - 8) * 0.01f;
		byte[] raw = GgufKQuantCodec.encode(host, QuantizationLayout.TYPE_Q4_K);
		GgufReader.QuantizedTensor t = new GgufReader.QuantizedTensor(
				"t", QuantizationLayout.TYPE_Q4_K, (long) rows * cols, raw);
		float[] x = new float[cols];
		for (int i = 0; i < cols; i++)
			x[i] = ((i % 5) - 2) * 0.1f;
		// Training's frozen forward runs over the float activation (its backward pass
		// differentiates exactly that product), not the integer-dot inference default.
		float[] expected = LlamaTransformerHandler.matVecFloatActivation(t, x, 0, rows, cols);
		float[] got = LoraResidentWeights.matVec(t, null, null, x, rows, cols);
		assertThat(got).containsExactly(expected);
	}

	@Test
	@DisplayName("matVec / transposedMatVec fall back to CPU when resident is null")
	void cpuFallback_whenNoResident() {
		// 2×3 F32 row-major
		float[] A = { 1f, 2f, 3f, 4f, 5f, 6f };
		float[] x = { 1f, 0f, -1f };
		float[] y = LoraResidentWeights.matVecDense(A, null, x, 2, 3);
		assertThat(y).hasSize(2);
		assertThat(y[0]).isCloseTo(-2f, within(1e-5f));
		assertThat(y[1]).isCloseTo(-2f, within(1e-5f));

		float[] g = { 1f, 2f };
		float[] xT = LoraResidentWeights.transposedMatVecDense(A, null, g, 2, 3);
		assertThat(xT).hasSize(3);
		assertThat(xT[0]).isCloseTo(9f, within(1e-5f));
		assertThat(xT[1]).isCloseTo(12f, within(1e-5f));
		assertThat(xT[2]).isCloseTo(15f, within(1e-5f));
	}

	@Test
	@DisplayName("rowMajorSlice extracts contiguous row blocks")
	void rowMajorSlice() {
		float[] full = { 1f, 2f, 3f, 4f, 5f, 6f };
		assertThat(LoraResidentWeights.rowMajorSlice(full, 1, 1, 3)).containsExactly(4f, 5f, 6f);
	}

	@Test
	@DisplayName("isVramOom detects cudaMalloc / hipMalloc messages")
	void isVramOom() {
		assertThat(LoraResidentWeights.isVramOom(new IllegalStateException("cudaMalloc failed"))).isTrue();
		assertThat(LoraResidentWeights.isVramOom(new IllegalStateException("hipMalloc OOM"))).isTrue();
		assertThat(LoraResidentWeights.isVramOom(new IllegalStateException("other"))).isFalse();
		assertThat(LoraResidentWeights.isVramOom(new IllegalStateException())).isFalse();
	}

	@Test
	@DisplayName("tryRecoverFromUploadOom falls back under auto and runs closer")
	void tryRecover_autoFallback() {
		System.setProperty("juno.lora.train.device", LoraTrainDevice.AUTO);
		AtomicBoolean closed = new AtomicBoolean(false);
		boolean ok = LoraResidentWeights.tryRecoverFromUploadOom(
				new IllegalStateException("cudaMalloc: out of memory"),
				Logger.getLogger("test"),
				() -> closed.set(true));
		assertThat(ok).isTrue();
		assertThat(closed).isTrue();
		assertThat(LoraTrainNotices.drain()).containsExactly(LoraTrainNotices.CPU_RESIDENT);
	}

	@Test
	@DisplayName("tryRecoverFromUploadOom fails closed under gpu mode")
	void tryRecover_gpuFailsClosed() {
		System.setProperty("juno.lora.train.device", LoraTrainDevice.GPU);
		AtomicBoolean closed = new AtomicBoolean(false);
		assertThatThrownBy(() -> LoraResidentWeights.tryRecoverFromUploadOom(
				new IllegalStateException("hipMalloc failed"),
				Logger.getLogger("test"),
				() -> closed.set(true)))
				.isInstanceOf(IllegalStateException.class)
				.hasMessageContaining("--lora-train-device=gpu")
				.hasMessageContaining("VRAM");
		assertThat(closed).isTrue();
		assertThat(LoraTrainNotices.drain()).isEmpty();
	}

	@Test
	@DisplayName("tryRecoverFromUploadOom rethrows non-VRAM errors after close")
	void tryRecover_rethrowsOther() {
		System.setProperty("juno.lora.train.device", LoraTrainDevice.AUTO);
		AtomicBoolean closed = new AtomicBoolean(false);
		assertThatThrownBy(() -> LoraResidentWeights.tryRecoverFromUploadOom(
				new IllegalStateException("kernel launch failed"),
				Logger.getLogger("test"),
				() -> closed.set(true)))
				.isInstanceOf(IllegalStateException.class)
				.hasMessageContaining("kernel launch");
		assertThat(closed).isTrue();
	}
}
