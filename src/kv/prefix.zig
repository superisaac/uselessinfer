//! The hash chain of the prefix cache. A block's hash depends on the hashes of all blocks before it, its token ids
//! and an optional per-request salt, so two requests share a block only if their whole prefix (and salt) is equal.
//! Block tokens are re-verified on every hit anyway; the hash just finds the candidates. Wyhash with fixed seeds is
//! deterministic across runs and platforms, which the SSD file names rely on.
const std = @import("std");

/// Seed of the chain when the request carries no salt.
pub const salt_seed: u64 = 0x243f_6a88_85a3_08d3;

/// Hash of the per-request `cache_salt` (the parent of block 0's hash).
pub fn saltHash(salt: []const u8) u64 {
    if (salt.len == 0) return salt_seed;
    return std.hash.Wyhash.hash(salt_seed, salt);
}

/// Hash of the next block of the chain: the parent hash mixed with the block's token ids.
pub fn blockHash(parent: u64, tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(parent, std.mem.sliceAsBytes(tokens));
}

const testing = std.testing;

test "the chain depends on the parent, the tokens and the salt" {
    const a = [_]u32{ 1, 2, 3, 4 };
    const b = [_]u32{ 5, 6, 7, 8 };
    const s0 = saltHash("");
    try testing.expectEqual(salt_seed, s0);
    const s1 = saltHash("user-1");
    const s2 = saltHash("user-2");
    try testing.expect(s1 != s2 and s1 != s0);
    try testing.expectEqual(saltHash("user-1"), s1); // deterministic
    const h0 = blockHash(s0, &a);
    const h1 = blockHash(h0, &b);
    try testing.expect(h0 != blockHash(s0, &b)); // tokens matter
    try testing.expect(h1 != blockHash(s1, &a)); // parent matters
    try testing.expect(blockHash(h0, &b) == h1); // deterministic
    const sa = blockHash(s1, &a);
    const sb = blockHash(s2, &a);
    try testing.expect(sa != sb); // different salts differ from block 0 on
}
