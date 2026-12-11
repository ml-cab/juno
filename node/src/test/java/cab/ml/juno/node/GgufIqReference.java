package cab.ml.juno.node;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * Reference decoding of GGUF's IQ formats for the tests, written independently of {@link GgufIqQuantCodec}: one
 * weight at a time, from its position in the block (sub-block {@code ib} of 32 weights, group {@code l} of 8, element
 * {@code j}), reading every field with a {@link ByteBuffer}. Only the grid tables are shared with the codec (they are
 * checked against the published tables by {@code GgufIqGridsTest}); the IQ4 levels are written out here again.
 *
 * <p>Per weight, for the block scale {@code d} (FP16 at byte 0, except IQ1_M):
 * <pre>
 *   IQ2_XXS  sub-block words a0 = u32[2+8ib], a1 = u32[2+8ib+4]; index = byte l of a0; scale s = a1 >>> 28;
 *            sign index t = (a1 >>> 7l) & 127, negated when bit j of t is set (j < 7), or for j = 7 when t has an
 *            odd number of set bits;                              w = d * (0.5 + s) * 0.25 * g * sign
 *   IQ2_XS   q = u16[2 + 2(4ib+l)]; index q & 511, sign index q >>> 9 as above; s = nibble (l < 2 ? low : high) of
 *            byte[66+ib];                                         w = d * (0.5 + s) * 0.25 * g * sign
 *   IQ2_S    index = byte[2+4ib+l] + 256 * ((byte[66+ib] >> 2l) & 3); sign bit j of byte[34+4ib+l];
 *            s = nibble of byte[74+ib] as IQ2_XS;                 w = d * (0.5 + s) * 0.25 * g * sign
 *   IQ3_XXS  grid entry byte[2 + 8ib + 2l + j/4], magnitude byte j%4 of it; a = u32[66+4ib], s = a >>> 28, sign index
 *            (a >>> 7l) & 127 as IQ2_XXS;                         w = d * (0.5 + s) * 0.5 * g * sign
 *   IQ3_S    index = byte[2 + 8ib + 2l + j/4] + 256 * bit (2l + j/4) of byte[66+ib], magnitude byte j%4; sign bit j of
 *            byte[74+4ib+l]; s = nibble ib%2 of byte[106 + ib/2]; w = d * (1 + 2s) * g * sign
 *   IQ1_S    h = u16[34+2ib]; index = byte[2+4ib+l] + 256 * ((h >> 3l) & 7); s = (h >> 12) & 7; delta = -1/8 when
 *            h >= 0x8000, else 1/8; g the signed byte j;          w = d * (2s + 1) * (g + delta)
 *   IQ1_M    no d field: d is the FP16 made of the top nibbles of the four scale words u16[48 + 2k], k = 0 lowest;
 *            qh byte h = byte[32 + 2ib + l/2], its low half for even l, its high half for odd l (3 index bits, then the
 *            delta bit); index = byte[4ib+l] + 256 * (those 3 bits); delta = -1/8 when the delta bit is set, else 1/8;
 *            s = 3 bits of u16[48 + 2(ib/2)] from bit 6(ib%2) + 3(l/2);   w = d * (2s + 1) * (g + delta)
 *   IQ4_NL   32 weights: q = low nibble of byte[2+i] (i < 16), high nibble of byte[2+i-16] (i >= 16);  w = d * v[q]
 *   IQ4_XS   s = nibble ib%2 of byte[4 + ib/2] + 16 * ((u16[2] >> 2ib) & 3); k = i % 32, q = low nibble of
 *            byte[8+16ib+k] (k < 16) or high nibble of byte[8+16ib+k-16];   w = d * (s - 32) * v[q]
 * </pre>
 */
final class GgufIqReference {

	/** The 16 IQ4_NL levels, as published with the format. */
	private static final int[] LEVELS = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

	private GgufIqReference() {
	}

	/** Sets the block scale of the block at {@code block} of any IQ type to {@code v}. */
	static void putScale(int type, byte[] raw, int block, float v) {
		if (type == 29) {
			putIq1mScale(raw, block, v);
			return;
		}
		short h = Float.floatToFloat16(v);
		raw[block] = (byte) h;
		raw[block + 1] = (byte) (h >> 8);
	}

	static int blockWeights(int type) {
		return type == 20 ? 32 : 256;
	}

	static int blockBytes(int type) {
		return switch (type) {
		case 16 -> 2 + 64;
		case 17 -> 2 + 64 + 8;
		case 18 -> 2 + 64 + 32;
		case 19 -> 2 + 32 + 16;
		case 20 -> 2 + 16;
		case 21 -> 2 + 64 + 8 + 32 + 4;
		case 22 -> 2 + 32 + 32 + 8 + 8;
		case 23 -> 2 + 2 + 4 + 128;
		case 29 -> 32 + 16 + 8;
		default -> throw new IllegalArgumentException("type " + type);
		};
	}

	/** Every weight of the blocks in {@code raw}, in order. */
	static float[] decode(int type, byte[] raw) {
		int bw = blockWeights(type), bb = blockBytes(type);
		int blocks = raw.length / bb;
		ByteBuffer in = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
		float[] y = new float[blocks * bw];
		for (int b = 0; b < blocks; b++)
			for (int i = 0; i < bw; i++)
				y[b * bw + i] = weight(type, in, b * bb, i);
		return y;
	}

	private static float weight(int type, ByteBuffer in, int o, int i) {
		int ib = i / 32, l = (i % 32) / 8, j = i % 8;
		float d = type == 29 ? iq1mScale(in, o) : GgufReader.f16ToF32(in.getShort(o));
		switch (type) {
		case 29 -> {
			int h = in.get(o + 32 + 2 * ib + l / 2) & 0xFF;
			int half = (h >> (4 * (l % 2))) & 15;
			int g = (byte) (GgufIqGrids.IQ1S[(in.get(o + 4 * ib + l) & 0xFF) + 256 * (half & 7)] >> (8 * j));
			int s = ((in.getShort(o + 48 + 2 * (ib / 2)) & 0xFFFF) >> (6 * (ib % 2) + 3 * (l / 2))) & 7;
			float dl = d * (2 * s + 1);
			float delta = half >= 8 ? -0.125f : 0.125f;
			return dl * (g + delta);
		}
		case 16 -> {
			int a1 = in.getInt(o + 2 + 8 * ib + 4);
			int g = magnitude8(GgufIqGrids.IQ2XXS[in.get(o + 2 + 8 * ib + l) & 0xFF], j);
			float db = d * (0.5f + (a1 >>> 28)) * 0.25f;
			return db * g * sign7(a1 >>> (7 * l) & 127, j);
		}
		case 17 -> {
			int q = in.getShort(o + 2 + 2 * (4 * ib + l)) & 0xFFFF;
			int g = magnitude8(GgufIqGrids.IQ2XS[q & 511], j);
			float db = d * (0.5f + nibble(in.get(o + 66 + ib), l < 2 ? 0 : 1)) * 0.25f;
			return db * g * sign7(q >>> 9, j);
		}
		case 22 -> {
			int index = (in.get(o + 2 + 4 * ib + l) & 0xFF) + 256 * ((in.get(o + 66 + ib) >> (2 * l)) & 3);
			int g = magnitude8(GgufIqGrids.IQ2S[index], j);
			float db = d * (0.5f + nibble(in.get(o + 74 + ib), l < 2 ? 0 : 1)) * 0.25f;
			return db * g * signBit(in.get(o + 34 + 4 * ib + l), j);
		}
		case 18 -> {
			int entry = GgufIqGrids.IQ3XXS[in.get(o + 2 + 8 * ib + 2 * l + j / 4) & 0xFF];
			int a = in.getInt(o + 66 + 4 * ib);
			float db = d * (0.5f + (a >>> 28)) * 0.5f;
			return db * magnitude4(entry, j % 4) * sign7(a >>> (7 * l) & 127, j);
		}
		case 21 -> {
			int high = (in.get(o + 66 + ib) >> (2 * l + j / 4)) & 1;
			int entry = GgufIqGrids.IQ3S[(in.get(o + 2 + 8 * ib + 2 * l + j / 4) & 0xFF) + 256 * high];
			float db = d * (1 + 2 * nibble(in.get(o + 106 + ib / 2), ib % 2));
			return db * magnitude4(entry, j % 4) * signBit(in.get(o + 74 + 4 * ib + l), j);
		}
		case 19 -> {
			int h = in.getShort(o + 34 + 2 * ib) & 0xFFFF;
			int index = (in.get(o + 2 + 4 * ib + l) & 0xFF) + 256 * ((h >> (3 * l)) & 7);
			int g = (byte) (GgufIqGrids.IQ1S[index] >> (8 * j));
			float dl = d * (2 * ((h >> 12) & 7) + 1);
			float delta = h >= 0x8000 ? -0.125f : 0.125f;
			return dl * (g + delta);
		}
		case 20 -> {
			int q = i < 16 ? in.get(o + 2 + i) & 15 : (in.get(o + 2 + i - 16) & 0xFF) >> 4;
			return d * LEVELS[q];
		}
		case 23 -> {
			int sh = in.getShort(o + 2) & 0xFFFF;
			int s = nibble(in.get(o + 4 + ib / 2), ib % 2) + 16 * ((sh >> (2 * ib)) & 3);
			int k = i % 32;
			int q = k < 16 ? in.get(o + 8 + 16 * ib + k) & 15 : (in.get(o + 8 + 16 * ib + k - 16) & 0xFF) >> 4;
			float dl = d * (s - 32);
			return dl * LEVELS[q];
		}
		default -> throw new IllegalArgumentException("type " + type);
		}
	}

	/** IQ1_M's block scale: nibble k of the FP16 is the top nibble of scale word k. */
	private static float iq1mScale(ByteBuffer in, int o) {
		int bits = 0;
		for (int k = 0; k < 4; k++)
			bits |= ((in.getShort(o + 48 + 2 * k) & 0xFFFF) >> 12) << (4 * k);
		return GgufReader.f16ToF32((short) bits);
	}

	/** Sets the block scale of the IQ1_M block at {@code block} to {@code v}, keeping the 3-bit scales. */
	static void putIq1mScale(byte[] raw, int block, float v) {
		int h = Float.floatToFloat16(v) & 0xFFFF;
		for (int k = 0; k < 4; k++) {
			int at = block + 49 + 2 * k;
			raw[at] = (byte) ((raw[at] & 0x0F) | ((h >> (4 * k)) & 15) << 4);
		}
	}

	/** Byte {@code j} of an 8-byte grid entry, unsigned. */
	private static int magnitude8(long entry, int j) {
		return (int) ((entry >> (8 * j)) & 0xFF);
	}

	/** Byte {@code j} of a 4-byte grid entry, unsigned. */
	private static int magnitude4(int entry, int j) {
		return (entry >> (8 * j)) & 0xFF;
	}

	/** Nibble {@code which} (0 low, 1 high) of {@code b}. */
	private static int nibble(byte b, int which) {
		return ((b & 0xFF) >> (4 * which)) & 15;
	}

	/** -1 when bit {@code j} of the sign byte is set, else 1. */
	private static float signBit(byte s, int j) {
		return ((s >> j) & 1) == 1 ? -1f : 1f;
	}

	/** The sign of element {@code j} from a 7-bit sign index: its bit j, and for j = 7 the parity of its bits. */
	private static float sign7(int t, int j) {
		boolean negative = j < 7 ? ((t >> j) & 1) == 1 : Integer.bitCount(t) % 2 == 1;
		return negative ? -1f : 1f;
	}
}
