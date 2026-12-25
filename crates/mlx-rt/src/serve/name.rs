//! The names of full blocks of a KV cache: a 128-bit hash of the parent block's name, the block's
//! tokens and what else decides its contents.
//!
//! The hash is SipHash-2-4 with a 128-bit output (Aumasson and Bernstein, "SipHash: a fast
//! short-input PRF", 2012), written here from the paper so that a name does not depend on a
//! library's choice of hasher: names are written to disk by the disk tier and must stay the same
//! across versions of the program.

/// The name of a full block: what was read to fill it, from the first token of the sequence on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockName(pub [u8; 16]);

impl BlockName {
    /// The name as 32 lowercase hexadecimal digits, as file names of the disk tier use it.
    pub fn hex(&self) -> String {
        self.0.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// The name from 32 hexadecimal digits.
    pub fn from_hex(text: &str) -> Option<BlockName> {
        if text.len() != 32 || !text.is_ascii() {
            return None;
        }
        let mut name = [0u8; 16];
        for (i, byte) in name.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
        }
        Some(BlockName(name))
    }
}

/// What besides its tokens decides what a block holds, hashed into every name.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NameKeys<'a> {
    /// The model's weights and cache layout
    pub fingerprint: [u8; 16],
    /// Given per request by a caller whose clients must not share caches
    pub salt: Option<[u8; 16]>,
    /// The content hashes of the media whose placeholder tokens fall in the block
    pub media: &'a [[u8; 16]],
    /// [`AdapterRef::key`](crate::lora::AdapterRef::key) of the adapter the request runs with:
    /// what one adapter computed is never found by a request with another, or with none
    pub adapter: Option<[u8; 16]>,
}

/// The key of the hash: a constant, so that names are the same in every process.
const KEY: [u64; 2] = [0x6d6c_782d_7274_2d6b, 0x762d_626c_6f63_6b73];

impl BlockName {
    /// The name of a block holding `tokens` after the block named `parent` (`None` for the first
    /// block of a sequence).
    pub fn new(parent: Option<BlockName>, tokens: &[u32], keys: &NameKeys<'_>) -> BlockName {
        name(parent, tokens, keys)
    }
}

fn name(parent: Option<BlockName>, tokens: &[u32], keys: &NameKeys<'_>) -> BlockName {
    let mut bytes = Vec::with_capacity(64 + 4 * tokens.len() + 16 * keys.media.len());
    match parent {
        Some(parent) => {
            bytes.push(1);
            bytes.extend_from_slice(&parent.0);
        }
        None => bytes.push(0),
    }
    bytes.extend_from_slice(&keys.fingerprint);
    match keys.salt {
        Some(salt) => {
            bytes.push(1);
            bytes.extend_from_slice(&salt);
        }
        None => bytes.push(0),
    }
    bytes.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    for token in tokens {
        bytes.extend_from_slice(&token.to_le_bytes());
    }
    bytes.extend_from_slice(&(keys.media.len() as u32).to_le_bytes());
    for media in keys.media {
        bytes.extend_from_slice(media);
    }
    // nothing for a request without an adapter: its names are what they were before adapters
    if let Some(adapter) = keys.adapter {
        bytes.push(1);
        bytes.extend_from_slice(&adapter);
    }
    BlockName(siphash128(KEY, &bytes))
}

/// The key of [`build_fingerprint`]: another than the names' and the contents'.
const BUILD_KEY: [u64; 2] = [0x6d6c_782d_7274_2d62, 0x7569_6c64_2d6b_6579];

/// A model's fingerprint as the blocks of this build are named and written with it: the
/// fingerprint with the version of this library and the commits of MLX and mlx-c it is built from
/// hashed in. What a block holds depends on the code that computed it as well as on the weights,
/// so a block another version wrote to the disk tier has another name and is never found: its
/// prefix is read anew.
pub(crate) fn build_fingerprint(fingerprint: [u8; 16]) -> [u8; 16] {
    let (mlx, mlx_c) = mlx_rt_sys::pinned_commits();
    fingerprint_of_build(fingerprint, env!("CARGO_PKG_VERSION"), mlx, mlx_c)
}

fn fingerprint_of_build(fingerprint: [u8; 16], version: &str, mlx: &str, mlx_c: &str) -> [u8; 16] {
    let mut bytes = fingerprint.to_vec();
    // each with its length before it, so that no two builds give the same bytes
    for part in [version, mlx, mlx_c] {
        bytes.extend_from_slice(&(part.len() as u32).to_le_bytes());
        bytes.extend_from_slice(part.as_bytes());
    }
    siphash128(BUILD_KEY, &bytes)
}

/// The key of [`content_hash`]: another than the names', so that no content is a block's name.
const CONTENT_KEY: [u64; 2] = [0x6d6c_782d_7274_2d6d, 0x6564_6961_2d68_6173];

/// A hash of the bytes of a piece of media (an image file as it came, say), for
/// [`Media::hash`](crate::serve::Media) and as the key of a [`MediaCache`](crate::serve::MediaCache).
/// The same in every process and every version of the program, as block names must be: the hash
/// of a request's media is part of the names of the blocks that hold its tokens, and the disk
/// tier keeps blocks by their names.
pub fn content_hash(bytes: &[u8]) -> [u8; 16] {
    siphash128(CONTENT_KEY, bytes)
}

/// SipHash-2-4 with a 128-bit output: two rounds per word of the message, four at the end.
pub(crate) fn siphash128(key: [u64; 2], message: &[u8]) -> [u8; 16] {
    let mut v = [
        key[0] ^ 0x736f_6d65_7073_6575,
        key[1] ^ 0x646f_7261_6e64_6f6d ^ 0xee,
        key[0] ^ 0x6c79_6765_6e65_7261,
        key[1] ^ 0x7465_6462_7974_6573,
    ];
    let mut words = message.chunks_exact(8);
    for word in &mut words {
        let m = u64::from_le_bytes(word.try_into().expect("chunks of eight bytes"));
        v[3] ^= m;
        round(&mut v);
        round(&mut v);
        v[0] ^= m;
    }
    let mut last = [0u8; 8];
    let rest = words.remainder();
    last[..rest.len()].copy_from_slice(rest);
    let m = u64::from_le_bytes(last) | ((message.len() as u64 & 0xff) << 56);
    v[3] ^= m;
    round(&mut v);
    round(&mut v);
    v[0] ^= m;

    v[2] ^= 0xee;
    for _ in 0..4 {
        round(&mut v);
    }
    let first = v[0] ^ v[1] ^ v[2] ^ v[3];
    v[1] ^= 0xdd;
    for _ in 0..4 {
        round(&mut v);
    }
    let second = v[0] ^ v[1] ^ v[2] ^ v[3];
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&first.to_le_bytes());
    out[8..].copy_from_slice(&second.to_le_bytes());
    out
}

fn round(v: &mut [u64; 4]) {
    v[0] = v[0].wrapping_add(v[1]);
    v[1] = v[1].rotate_left(13) ^ v[0];
    v[0] = v[0].rotate_left(32);
    v[2] = v[2].wrapping_add(v[3]);
    v[3] = v[3].rotate_left(16) ^ v[2];
    v[0] = v[0].wrapping_add(v[3]);
    v[3] = v[3].rotate_left(21) ^ v[0];
    v[2] = v[2].wrapping_add(v[1]);
    v[1] = v[1].rotate_left(17) ^ v[2];
    v[2] = v[2].rotate_left(32);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key 00 01 .. 0f of the reference implementation's test vectors
    fn reference_key() -> [u64; 2] {
        let bytes: Vec<u8> = (0..16).collect();
        [u64::from_le_bytes(bytes[..8].try_into().unwrap()), u64::from_le_bytes(bytes[8..].try_into().unwrap())]
    }

    #[test]
    fn another_version_or_another_core_is_another_fingerprint() {
        let print = [7u8; 16];
        let of = |version: &str, mlx: &str, mlx_c: &str| fingerprint_of_build(print, version, mlx, mlx_c);
        let this = of("0.3.3", "aaaa", "bbbb");
        assert_eq!(this, of("0.3.3", "aaaa", "bbbb"));
        assert_ne!(this, print);
        assert_ne!(this, of("0.3.2", "aaaa", "bbbb"), "another version of the library");
        assert_ne!(this, of("0.3.3", "aaab", "bbbb"), "another commit of MLX");
        assert_ne!(this, of("0.3.3", "aaaa", "bbbc"), "another commit of mlx-c");
        assert_ne!(this, of("0.3.3a", "aaa", "bbbb"), "the parts do not run together");
        assert_ne!(this, fingerprint_of_build([8; 16], "0.3.3", "aaaa", "bbbb"), "another model");
        // this build's: the same every time, and not the model's own
        assert_eq!(build_fingerprint(print), build_fingerprint(print));
        assert_ne!(build_fingerprint(print), print);
        let (mlx, mlx_c) = mlx_rt_sys::pinned_commits();
        assert_eq!(build_fingerprint(print), of(env!("CARGO_PKG_VERSION"), mlx, mlx_c));
    }

    /// A block's name under the fingerprint of one build is not its name under another's.
    #[test]
    fn a_block_has_another_name_in_another_build() {
        let name_in = |version: &str| {
            let fingerprint = fingerprint_of_build([1; 16], version, "aaaa", "bbbb");
            name(None, &[1, 2, 3], &NameKeys { fingerprint, salt: None, media: &[], adapter: None })
        };
        assert_eq!(name_in("0.3.3"), name_in("0.3.3"));
        assert_ne!(name_in("0.3.2"), name_in("0.3.3"));
    }

    #[test]
    fn matches_the_reference_vectors() {
        // vectors_sip128 of the reference implementation: messages 00, 00 01, ... of length 0, 1, 15
        let expected: [(usize, [u8; 16]); 3] = [
            (0, [0xa3, 0x81, 0x7f, 0x04, 0xba, 0x25, 0xa8, 0xe6, 0x6d, 0xf6, 0x72, 0x14, 0xc7, 0x55, 0x02, 0x93]),
            (1, [0xda, 0x87, 0xc1, 0xd8, 0x6b, 0x99, 0xaf, 0x44, 0x34, 0x76, 0x59, 0x11, 0x9b, 0x22, 0xfc, 0x45]),
            (15, [0x54, 0x93, 0xe9, 0x99, 0x33, 0xb0, 0xa8, 0x11, 0x7e, 0x08, 0xec, 0x0f, 0x97, 0xcf, 0xc3, 0xd9]),
        ];
        for (length, hash) in expected {
            let message: Vec<u8> = (0..length as u8).collect();
            assert_eq!(siphash128(reference_key(), &message), hash, "message of {length} bytes");
        }
    }

    #[test]
    fn names_depend_on_everything_that_decides_a_block() {
        let keys = NameKeys { fingerprint: [1; 16], salt: None, media: &[], adapter: None };
        let first = name(None, &[1, 2, 3], &keys);
        assert_eq!(first, name(None, &[1, 2, 3], &keys));
        assert_ne!(first, name(None, &[1, 2, 4], &keys));
        assert_ne!(first, name(Some(first), &[1, 2, 3], &keys));
        assert_ne!(first, name(None, &[1, 2, 3], &NameKeys { fingerprint: [2; 16], ..keys }));
        assert_ne!(first, name(None, &[1, 2, 3], &NameKeys { salt: Some([0; 16]), ..keys }));
        assert_ne!(first, name(None, &[1, 2, 3], &NameKeys { media: &[[0; 16]], ..keys }));
        let adapted = name(None, &[1, 2, 3], &NameKeys { adapter: Some([0; 16]), ..keys });
        assert_ne!(first, adapted);
        assert_ne!(adapted, name(None, &[1, 2, 3], &NameKeys { adapter: Some([1; 16]), ..keys }));
        // an adapter is not taken for a salt, nor for the hash of an image
        assert_ne!(adapted, name(None, &[1, 2, 3], &NameKeys { salt: Some([0; 16]), ..keys }));
        assert_ne!(adapted, name(None, &[1, 2, 3], &NameKeys { media: &[[0; 16]], ..keys }));
        assert_eq!(BlockName::from_hex(&first.hex()), Some(first));
    }
}
