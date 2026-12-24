//! Decoding quantized blocks back into `f32` weights.

pub fn read_nibble(byte: u8) -> (u8, u8) {
    let low_nibble = byte & 0x0F;
    let high_nibble = byte >> 4;
    (low_nibble, high_nibble)
}

pub fn q4_0_weight(nible: u8, scale: f32) -> f32 {
    let signed_nibble = nible as i32 - 8;
    let weight = scale * (signed_nibble as f32);
    weight
}

pub fn f16_parts(scale_bytes: u16) -> (u16, u16, u16) {
    let sign = scale_bytes >> 15;
    let exponent = (scale_bytes >> 10) & 0x1F;
    let fraction = scale_bytes & 0x3FF;
    (sign, exponent, fraction)
}

pub fn f16_to_f32(scale: u16) -> f32 {
    let (sign, expo, fract) = f16_parts(scale);
    let sign_mult = if sign == 1 { -1.0 } else { 1.0 };

    match (expo, fract) {
        (0, 0) => 0.0 * sign_mult,

        (0, _) => {
            let float_fract = fract as f32;
            sign_mult * (float_fract / 1024.0) * 2.0_f32.powi(-14)
        }

        (0x1F, 0) => {
            if sign == 1 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        }

        (0x1F, _) => f32::NAN,

        _ => {
            let signed_expo = expo as i32;
            let float_fract = fract as f32;
            sign_mult * (1.0 + float_fract / 1024.0) * 2.0_f32.powi(signed_expo - 15)
        }
    }
}

pub fn decode_q4_0_block(block: &[u8; 18]) -> [f32; 32] {
    let scale_u16: u16 = u16::from_le_bytes([block[0], block[1]]);
    let scale = f16_to_f32(scale_u16);

    let mut block_buf = [0.0; 32];

    for i in 0..16 {
        let (lo_nibble, hi_nibbble) = read_nibble(block[i + 2]);
        block_buf[i] = q4_0_weight(lo_nibble, scale);
        block_buf[i + 16] = q4_0_weight(hi_nibbble, scale)
    }

    block_buf
}

pub fn decode_q8_0_block(block: &[u8; 34]) -> [f32; 32] {
    let scale_u16: u16 = u16::from_le_bytes([block[0], block[1]]);
    let scale = f16_to_f32(scale_u16);

    let mut block_buf = [0.0; 32];

    for i in 0..32 {
        let signed_byte = block[i + 2] as i8;
        block_buf[i] = scale * signed_byte as f32;
    }

    block_buf
}

pub fn decode_q4_1_block(block: &[u8; 20]) -> [f32; 32] {
    let scale_u16: u16 = u16::from_le_bytes([block[0], block[1]]);
    let scale = f16_to_f32(scale_u16);

    let m_u16: u16 = u16::from_le_bytes([block[2], block[3]]);
    let m = f16_to_f32(m_u16);

    let mut block_buf = [0.0; 32];

    for i in 0..16 {
        let (lo_nibble, hi_nibbble) = read_nibble(block[i + 4]);
        block_buf[i] = scale * lo_nibble as f32 + m;
        block_buf[i + 16] = scale * hi_nibbble as f32 + m;
    }

    block_buf
}

/// Q5_0 keeps the low 4 bits of each number in a nibble and the fifth bits of all
/// 32 weights together in `high_bits`: bit `j` belongs to weight `j`.
pub fn decode_q5_0_block(block: &[u8; 22]) -> [f32; 32] {
    let scale_u16: u16 = u16::from_le_bytes([block[0], block[1]]);
    let scale = f16_to_f32(scale_u16);

    let high_bits = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);

    let mut block_buf = [0.0; 32];

    for i in 0..16 {
        let (lo_nibble, hi_nibble) = read_nibble(block[i + 6]);
        let lo_bit = (high_bits >> i) & 1;
        let hi_bit = (high_bits >> (i + 16)) & 1;

        let lo_number = lo_nibble as i32 + 16 * lo_bit as i32;
        let hi_number = hi_nibble as i32 + 16 * hi_bit as i32;

        block_buf[i] = scale * (lo_number - 16) as f32;
        block_buf[i + 16] = scale * (hi_number - 16) as f32;
    }

    block_buf
}

pub fn decode_q5_1_block(block: &[u8; 24]) -> [f32; 32] {
    let scale_u16: u16 = u16::from_le_bytes([block[0], block[1]]);
    let scale = f16_to_f32(scale_u16);

    let m_u16: u16 = u16::from_le_bytes([block[2], block[3]]);
    let m = f16_to_f32(m_u16);

    let high_bits = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);

    let mut block_buf = [0.0; 32];

    for i in 0..16 {
        let (lo_nibble, hi_nibble) = read_nibble(block[i + 8]);
        let lo_bit = (high_bits >> i) & 1;
        let hi_bit = (high_bits >> (i + 16)) & 1;

        let lo_number = lo_nibble as i32 + 16 * lo_bit as i32;
        let hi_number = hi_nibble as i32 + 16 * hi_bit as i32;

        block_buf[i] = scale * lo_number as f32 + m;
        block_buf[i + 16] = scale * hi_number as f32 + m;
    }

    block_buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_nibble() {
        assert_eq!(read_nibble(0x74), (4, 7));
        assert_eq!(read_nibble(0x2d), (13, 2));
        assert_eq!(read_nibble(0xb5), (5, 11));
    }

    #[test]
    fn get_weights() {
        assert_eq!(q4_0_weight(0, 0.5), (-4.0));
        assert_eq!(q4_0_weight(4, 0.5), (-2.0));
        assert_eq!(q4_0_weight(8, 0.5), (0.0));
        assert_eq!(q4_0_weight(15, 0.5), (3.5));
    }

    #[test]
    fn scale_bit_check() {
        assert_eq!(f16_parts(0x1898), (0, 6, 152));
        assert_eq!(f16_parts(0x3C00), (0, 15, 0));
        assert_eq!(f16_parts(0xB800), (1, 14, 0));
    }

    #[test]
    fn scale_conversion_check() {
        assert_eq!(f16_to_f32(0x1898), (0.0022430419921875));
        assert_eq!(f16_to_f32(0x3C00), (1.0));
        assert_eq!(f16_to_f32(0xB800), (-0.5));
        assert_eq!(f16_to_f32(0x3E00), 1.5);
    }

    #[test]
    fn f16_exponent_zero_has_no_hidden_one() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x0200), 0.000030517578125);
        assert_eq!(f16_to_f32(0x8200), -0.000030517578125);
        // -0.0 == 0.0 in Rust, so the sign needs its own check.
        assert!(f16_to_f32(0x8000).is_sign_negative());
    }

    #[test]
    fn f16_exponent_31_is_infinity_or_nan() {
        assert_eq!(f16_to_f32(0x7C00), f32::INFINITY);
        assert_eq!(f16_to_f32(0xFC00), f32::NEG_INFINITY);
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    /// Scale 0.5, then 16 nibble bytes that are all different, so a wrong order shows up.
    #[test]
    fn decodes_a_q4_0_block() {
        let block = [
            0x00, 0x38, // scale: 0.5
            0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, //
            0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F,
        ];
        let weights = decode_q4_0_block(&block);

        // Low nibbles count up from 0 to 15, high nibbles count down from 15 to 0.
        for j in 0..16 {
            let up = (j as f32 - 8.0) * 0.5;
            let down = (7.0 - j as f32) * 0.5;
            assert_eq!(weights[j], up, "weight {j}");
            assert_eq!(weights[j + 16], down, "weight {}", j + 16);
        }
    }

    /// Scale 0.5. The bytes cover both ends of `i8` and the values around zero.
    #[test]
    fn decodes_a_q8_0_block() {
        let mut block = [0u8; 34];
        block[..2].copy_from_slice(&[0x00, 0x38]); // scale: 0.5
        block[2] = 0x05; // 5
        block[3] = 0x7F; // 127
        block[4] = 0x80; // -128
        block[5] = 0xFF; // -1
        block[33] = 0xFE; // -2, the last weight
        let weights = decode_q8_0_block(&block);

        assert_eq!(weights[..5], [2.5, 63.5, -64.0, -0.5, 0.0]);
        assert_eq!(weights[31], -1.0);
    }

    /// Scale 0.5, minimum 1.0, and 16 different nibble bytes.
    #[test]
    fn decodes_a_q4_1_block() {
        let block = [
            0x00, 0x38, // scale: 0.5
            0x00, 0x3C, // minimum: 1.0
            0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, //
            0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F,
        ];
        let weights = decode_q4_1_block(&block);

        // Low nibbles count up from 0 to 15, high nibbles count down from 15 to 0.
        for j in 0..16 {
            let up = j as f32 * 0.5 + 1.0;
            let down = (15.0 - j as f32) * 0.5 + 1.0;
            assert_eq!(weights[j], up, "weight {j}");
            assert_eq!(weights[j + 16], down, "weight {}", j + 16);
        }
    }

    /// The first block of row 12345 of `token_embd.weight`, from the real model.
    #[test]
    fn decodes_a_real_q5_0_block() {
        let block = [
            0x98, 0x18, // scale
            0x8a, 0xc4, 0x0e, 0x83, // fifth bits
            0x7a, 0x74, 0x2d, 0x13, 0x77, 0xfa, 0xe4, 0xe7, //
            0x06, 0x3d, 0x8a, 0x2f, 0xc0, 0xf9, 0xe3, 0x05,
        ];
        let scale = 0.0022430419921875;
        // Worked out separately in Python, from the bytes.
        let numbers = [
            -6, 4, -3, 3, -9, -6, -12, 7, -10, -3, 10, -1, -16, -7, 3, 5, //
            -9, 7, 2, 1, -9, -1, -2, -2, 0, 3, -8, -14, -4, -1, -2, 0,
        ];
        let weights = decode_q5_0_block(&block);
        for j in 0..32 {
            assert_eq!(weights[j], scale * numbers[j] as f32, "weight {j}");
        }
    }

    /// Only one fifth bit is set at a time, so each must reach its own weight.
    #[test]
    fn q5_0_high_bit_belongs_to_one_weight() {
        for j in 0..32 {
            let mut block = [0u8; 22];
            block[..2].copy_from_slice(&[0x00, 0x38]); // scale: 0.5
            block[2..6].copy_from_slice(&(1u32 << j).to_le_bytes());
            let mut expected = [-8.0; 32];
            expected[j] = 0.0;
            assert_eq!(decode_q5_0_block(&block), expected, "bit {j}");
        }
    }

    /// Scale 0.5, minimum 1.0. Fifth bits are on for weights 0-7 and 24-31 only.
    #[test]
    fn decodes_a_q5_1_block() {
        let block = [
            0x00, 0x38, // scale: 0.5
            0x00, 0x3C, // minimum: 1.0
            0xFF, 0x00, 0x00, 0xFF, // fifth bits
            0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, //
            0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F,
        ];
        let weights = decode_q5_1_block(&block);

        // Low nibbles count up from 0 to 15, high nibbles count down from 15 to 0.
        for j in 0..16 {
            let lo = if j < 8 { j + 16 } else { j };
            let hi = if j >= 8 { 15 - j + 16 } else { 15 - j };
            assert_eq!(weights[j], lo as f32 * 0.5 + 1.0, "weight {j}");
            assert_eq!(weights[j + 16], hi as f32 * 0.5 + 1.0, "weight {}", j + 16);
        }
    }
}
