package cab.ml.juno.node;

import static org.assertj.core.api.Assertions.assertThat;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.util.HexFormat;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/**
 * {@link GgufIqGrids} holds the published IQ tables value for value: the SHA-256 below was computed from the published
 * header (each grid's entries in order as little-endian uint64 or uint32, IQ2XXS, IQ2XS, IQ2S, IQ3XXS, IQ3S, IQ1S, then
 * the 16 IQ4_NL levels as int8) independently of this class, so a dropped, repeated or mistyped entry fails here.
 */
@DisplayName("GGUF IQ tables")
class GgufIqGridsTest {

	private static final String PUBLISHED_SHA256 = "37ee52a27f5b55dde62a9c6a96489bbf501ce0d71a75a89ba20cdba86a616377";

	@Test
	@DisplayName("the grids and the IQ4_NL levels hash to the published tables' SHA-256")
	void tables_match_the_published_digest() throws Exception {
		assertThat(GgufIqGrids.IQ2XXS).hasSize(256);
		assertThat(GgufIqGrids.IQ2XS).hasSize(512);
		assertThat(GgufIqGrids.IQ2S).hasSize(1024);
		assertThat(GgufIqGrids.IQ3XXS).hasSize(256);
		assertThat(GgufIqGrids.IQ3S).hasSize(512);
		assertThat(GgufIqGrids.IQ1S).hasSize(2048);
		assertThat(GgufIqGrids.IQ4NL_VALUES).hasSize(16);

		MessageDigest sha = MessageDigest.getInstance("SHA-256");
		for (long[] grid : new long[][] { GgufIqGrids.IQ2XXS, GgufIqGrids.IQ2XS, GgufIqGrids.IQ2S })
			sha.update(longs(grid));
		sha.update(ints(GgufIqGrids.IQ3XXS));
		sha.update(ints(GgufIqGrids.IQ3S));
		sha.update(longs(GgufIqGrids.IQ1S));
		sha.update(GgufIqGrids.IQ4NL_VALUES);
		assertThat(HexFormat.of().formatHex(sha.digest())).isEqualTo(PUBLISHED_SHA256);
	}

	@Test
	@DisplayName("the sign byte of a 7-bit sign index: its bits, and an eighth for even parity")
	void sign_bytes() {
		assertThat(GgufIqGrids.signs(0)).isEqualTo(0);
		assertThat(GgufIqGrids.signs(1)).isEqualTo(129);
		assertThat(GgufIqGrids.signs(3)).isEqualTo(3);
		assertThat(GgufIqGrids.signs(7)).isEqualTo(135);
		assertThat(GgufIqGrids.signs(127)).isEqualTo(255);
		for (int i = 0; i < 128; i++)
			assertThat(Integer.bitCount(GgufIqGrids.signs(i))).as("index %d", i).isEven();
	}

	private static byte[] longs(long[] v) {
		ByteBuffer b = ByteBuffer.allocate(8 * v.length).order(ByteOrder.LITTLE_ENDIAN);
		for (long x : v)
			b.putLong(x);
		return b.array();
	}

	private static byte[] ints(int[] v) {
		ByteBuffer b = ByteBuffer.allocate(4 * v.length).order(ByteOrder.LITTLE_ENDIAN);
		for (int x : v)
			b.putInt(x);
		return b.array();
	}
}
