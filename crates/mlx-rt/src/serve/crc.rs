//! The checksum of the disk tier's files: CRC-32C (Castagnoli, the polynomial of iSCSI and of
//! the `crc32c` instructions) over four lanes.
//!
//! The data is taken as words of eight bytes, and word `i` goes to lane `i % 4`: each lane is
//! the CRC-32C of every fourth word, and the checksum is the four of them. One lane alone is
//! bounded by the three cycles an instruction waits for the one before it; four lanes that do
//! not depend on each other run side by side, at about the speed the bytes come from memory.
//! What is left after the last whole word goes to the lane its word would have gone to, a byte
//! at a time. Whatever changes in the data changes the words of at least one lane, which that
//! lane's CRC misses once in 2^32 times, and never for a change within 32 bits of each other.
//!
//! The data may be given in parts ([`Lanes::update`]), each but the last a multiple of 32
//! bytes: a file is checked as it is read, while what was read is still in the processor's
//! cache.

/// Bytes of one round of the four lanes.
pub(crate) const STRIPE: usize = 32;

/// The four CRCs so far.
#[derive(Clone, Copy)]
pub(crate) struct Lanes([u32; 4]);

impl Lanes {
    pub fn new() -> Lanes {
        Lanes([!0; 4])
    }

    /// Takes `data` in: a multiple of [`STRIPE`] bytes, but for the last part of the data.
    pub fn update(&mut self, data: &[u8]) {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("crc") {
            // SAFETY: the processor has the instructions
            self.0 = unsafe { hardware(self.0, data) };
            return;
        }
        self.0 = software(self.0, data);
    }

    /// The checksum: the lanes' CRCs, four bytes each, least significant first.
    pub fn finish(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (lane, crc) in self.0.iter().enumerate() {
            out[4 * lane..4 * lane + 4].copy_from_slice(&(!crc).to_le_bytes());
        }
        out
    }
}

/// The checksum of `data` given at once.
pub(crate) fn checksum(data: &[u8]) -> [u8; 16] {
    let mut lanes = Lanes::new();
    lanes.update(data);
    lanes.finish()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn hardware(mut lanes: [u32; 4], data: &[u8]) -> [u32; 4] {
    use std::arch::aarch64::{__crc32cb, __crc32cd};
    let word = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().unwrap_or([0; 8]));
    let mut stripes = data.chunks_exact(STRIPE);
    let [mut a, mut b, mut c, mut d] = lanes;
    for stripe in &mut stripes {
        a = __crc32cd(a, word(&stripe[0..8]));
        b = __crc32cd(b, word(&stripe[8..16]));
        c = __crc32cd(c, word(&stripe[16..24]));
        d = __crc32cd(d, word(&stripe[24..32]));
    }
    lanes = [a, b, c, d];
    for (lane, rest) in stripes.remainder().chunks(8).enumerate() {
        match rest.len() {
            8 => lanes[lane] = __crc32cd(lanes[lane], word(rest)),
            _ => rest.iter().for_each(|&byte| lanes[lane] = __crc32cb(lanes[lane], byte)),
        }
    }
    lanes
}

/// The table of CRC-32C a byte at a time, the polynomial reflected.
const TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 == 1 { (crc >> 1) ^ 0x82f6_3b78 } else { crc >> 1 };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// What [`hardware`] computes, without the instructions.
fn software(mut lanes: [u32; 4], data: &[u8]) -> [u32; 4] {
    for (word, bytes) in data.chunks(8).enumerate() {
        let lane = &mut lanes[word % 4];
        for &byte in bytes {
            *lane = (*lane >> 8) ^ TABLE[((*lane ^ byte as u32) & 0xff) as usize];
        }
    }
    lanes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bytes that depend on their position and on `seed`.
    fn bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect()
    }

    /// The CRC-32C of `data` alone, a byte at a time.
    fn plain(data: &[u8]) -> u32 {
        !data.iter().fold(!0u32, |crc, &byte| (crc >> 8) ^ TABLE[((crc ^ byte as u32) & 0xff) as usize])
    }

    #[test]
    fn a_lane_is_crc32c() {
        // the check value of CRC-32C, and RFC 3720's 32 bytes of zeros and of ones
        assert_eq!(plain(b"123456789"), 0xe306_9283);
        assert_eq!(plain(&[0; 32]), 0x8a91_36aa);
        assert_eq!(plain(&[0xff; 32]), 0x62a8_ab43);
        // up to eight bytes all go to the first lane
        let sum = checksum(b"12345678");
        assert_eq!(sum[..4], plain(b"12345678").to_le_bytes());
        assert_eq!(sum[4..], [0; 12]);
        // and every lane has every fourth word
        let data = bytes(8 * 4 * 5 + 13, 1);
        let sum = checksum(&data);
        for lane in 0..4 {
            let of_lane: Vec<u8> = data.chunks(8).skip(lane).step_by(4).flatten().copied().collect();
            assert_eq!(sum[4 * lane..4 * lane + 4], plain(&of_lane).to_le_bytes(), "lane {lane}");
        }
    }

    #[test]
    fn the_instructions_and_the_table_agree_at_every_length() {
        for len in (0..200).chain([1 << 10, (1 << 16) + 5, (1 << 20) + 31]) {
            let data = bytes(len, len as u64);
            let table = Lanes(software([!0; 4], &data)).finish();
            assert_eq!(checksum(&data), table, "{len} bytes");
        }
    }

    #[test]
    fn data_given_in_parts_has_the_checksum_of_the_whole() {
        let data = bytes(10 * STRIPE + 21, 7);
        for part in [STRIPE, 3 * STRIPE, 8 * STRIPE] {
            let mut lanes = Lanes::new();
            data.chunks(part).for_each(|chunk| lanes.update(chunk));
            assert_eq!(lanes.finish(), checksum(&data), "parts of {part}");
        }
    }

    #[test]
    fn any_changed_bit_and_any_other_length_change_the_checksum() {
        let data = bytes(1000, 3);
        let sum = checksum(&data);
        for at in 0..data.len() {
            for bit in [0, 3, 7] {
                let mut changed = data.clone();
                changed[at] ^= 1 << bit;
                assert_ne!(checksum(&changed), sum, "byte {at}, bit {bit}");
            }
        }
        for len in 0..data.len() {
            assert_ne!(checksum(&data[..len]), sum, "cut to {len}");
        }
        // two words of one lane exchanged
        let mut swapped = data.clone();
        swapped.copy_within(32..40, 0);
        swapped[32..40].copy_from_slice(&data[0..8]);
        assert_ne!(checksum(&swapped), sum);
    }
}
