//! Tests of the tiers: blocks go out of a store and come back into another slot of it, from memory and from files, also
//! after a restart; files that are corrupt, truncated, foreign or from another model are never used.
const std = @import("std");
const spec = @import("spec.zig");
const tier_mod = @import("tier.zig");
const Store = @import("store.zig").Store;
const cpu = @import("../backend/cpu/cpu.zig");
const backend = @import("../backend/backend.zig");

const testing = std.testing;
const gpa_ = testing.allocator;
const Tier = tier_mod.Tier;
const KVSpec = spec.KVSpec;

const bs = 4;
const fp_a: [32]u8 = @splat(1);
const fp_b: [32]u8 = @splat(2);

/// A small cache with two groups (full and sliding), K as q8_0 and V as f16, and a directory of its own.
const Rig = struct {
    be: backend.Backend,
    plan: spec.Plan,
    store: Store,
    tmp: testing.TmpDir,
    dir: []u8,

    fn create() !*Rig {
        const r = try testing.allocator.create(Rig);
        errdefer testing.allocator.destroy(r);
        r.be = try cpu.create(testing.allocator);
        errdefer r.be.deinit();
        const specs = [_]KVSpec{
            .{ .full = .{ .n_kv_heads = 2, .dk = 32, .dv = 32 } },
            .{ .sliding = .{ .n_kv_heads = 2, .dk = 32, .dv = 32, .window = 8 } },
            .{ .full = .{ .n_kv_heads = 2, .dk = 32, .dv = 32 } },
        };
        r.plan = try spec.plan(testing.allocator, &specs, .{ .block_size = bs, .dtype_k = .q8_0, .dtype_v = .f16, .prefix_cache = true, .tier = .{ .ram_bytes = 1 }, .budget = .{ .n_blocks = 8 } }, .{
            .max_num_seqs = 2,
            .max_model_len = 16,
            .max_num_batched_tokens = 8,
        }, 0);
        errdefer r.plan.deinit();
        r.store = try Store.init(testing.allocator, r.be, &r.plan);
        errdefer r.store.deinit();
        r.tmp = testing.tmpDir(.{});
        errdefer r.tmp.cleanup();
        r.dir = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/ssd", .{r.tmp.sub_path});
        return r;
    }

    fn destroy(r: *Rig) void {
        testing.allocator.free(r.dir);
        r.tmp.cleanup();
        r.store.deinit();
        r.plan.deinit();
        r.be.deinit();
        testing.allocator.destroy(r);
    }

    fn tier(r: *Rig, cfg: spec.KVConfig.Tier, fp: [32]u8) !*Tier {
        return Tier.create(testing.allocator, testing.io, &r.store, &r.plan, fp, cfg);
    }

    /// Where the files of the model with fingerprint `fp` are, relative to the temporary directory.
    fn modelDir(r: *Rig, buf: []u8, fp: [32]u8) []const u8 {
        _ = r;
        return std.fmt.bufPrint(buf, "ssd/{x}", .{fp[0..8]}) catch unreachable;
    }

    fn ssd(r: *Rig, max: usize) spec.KVConfig.Tier {
        return .{ .ssd_dir = r.dir, .ssd_max_bytes = max };
    }

    /// Block `block` of group `g` gets bytes that depend on `seed`.
    fn fill(r: *Rig, g: usize, block: u32, seed: u8) !void {
        const layers = r.plan.groups[g].layers;
        const bytes = try testing.allocator.alloc(u8, r.store.blockBytes(layers));
        defer testing.allocator.free(bytes);
        var prng = std.Random.DefaultPrng.init(seed);
        prng.random().bytes(bytes);
        try r.store.writeBlock(layers, block, bytes);
    }

    fn read(r: *Rig, g: usize, block: u32) ![]u8 {
        const layers = r.plan.groups[g].layers;
        const bytes = try testing.allocator.alloc(u8, r.store.blockBytes(layers));
        try r.store.readBlock(layers, block, bytes);
        return bytes;
    }

    fn expectSame(r: *Rig, g: usize, a: u32, b: u32) !void {
        const x = try r.read(g, a);
        defer testing.allocator.free(x);
        const y = try r.read(g, b);
        defer testing.allocator.free(y);
        try testing.expectEqualSlices(u8, x, y);
    }
};

const toks = [bs]u32{ 11, 12, 13, 14 };
const h1: u64 = 0xab00_0000_0000_0001;
const h2: u64 = 0x12cd_0000_0000_0002;
const h3: u64 = 0x77ee_0000_0000_0003;

test "a block saved to RAM, to a file, or to both comes back into another slot" {
    const r = try Rig.create();
    defer r.destroy();
    const configs = [_]spec.KVConfig.Tier{
        .{ .ram_bytes = 1 << 20 },
        r.ssd(0),
        .{ .ram_bytes = 1 << 20, .ssd_dir = r.dir },
    };
    for (configs, 0..) |cfg, ci| {
        r.tmp.dir.deleteTree(testing.io, "ssd") catch {}; // each configuration starts with an empty directory
        const t = try r.tier(cfg, fp_a);
        defer t.destroy();
        const hk = t.hooks();
        try testing.expectEqual(cfg.ssd_dir != null, hk.persistent);
        for ([_]usize{ 0, 1 }) |g| {
            const h = h1 + ci * 16 + g;
            try testing.expect(!hk.has(hk.ctx, g, h, 7));
            try r.fill(g, 1, @intCast(10 + g));
            hk.save(hk.ctx, g, h, 7, &toks, 1, true);
            try testing.expect(hk.has(hk.ctx, g, h, 7));
            try testing.expect(!hk.has(hk.ctx, g, h, 8)); // another parent is another block
            try r.fill(g, 1, 99); // the pool block is reused
            try testing.expect(hk.fetch(hk.ctx, g, h, 7, &toks, 3));
            try r.fill(g, 5, @intCast(10 + g));
            try r.expectSame(g, 3, 5);
            // The wrong tokens or parent never load.
            try testing.expect(!hk.fetch(hk.ctx, g, h, 7, &.{ 11, 12, 13, 15 }, 4));
            try testing.expect(!hk.fetch(hk.ctx, g, h, 6, &toks, 4));
        }
        const st = t.snapshot();
        if (cfg.ram_bytes > 0) try testing.expectEqual(@as(u64, 2), st.ram_blocks);
        if (cfg.ssd_dir != null) try testing.expectEqual(@as(u64, 2), st.ssd_files);
        try testing.expectEqual(@as(u64, 0), st.io_errors);
        try testing.expectEqual(if (cfg.ram_bytes > 0) @as(u64, 2) else 0, st.ram_hits);
        try testing.expectEqual(if (cfg.ram_bytes == 0) @as(u64, 2) else 0, st.ssd_hits);
    }
}

test "a restart finds the files of the same model and layout, and only those" {
    const r = try Rig.create();
    defer r.destroy();
    {
        const t = try r.tier(r.ssd(0), fp_a);
        defer t.destroy();
        const hk = t.hooks();
        try r.fill(0, 2, 1);
        try r.fill(1, 2, 2);
        hk.save(hk.ctx, 0, h1, 5, &toks, 2, false);
        hk.save(hk.ctx, 1, h2, 6, &toks, 2, false);
        hk.save(hk.ctx, 0, h1, 5, &toks, 2, false); // saving twice writes once
        try testing.expectEqual(@as(u64, 2), t.snapshot().ssd_writes);
    }
    {
        const t = try r.tier(r.ssd(0), fp_a);
        defer t.destroy();
        const hk = t.hooks();
        try testing.expectEqual(@as(u64, 2), t.snapshot().ssd_files);
        try testing.expect(hk.has(hk.ctx, 0, h1, 5) and hk.has(hk.ctx, 1, h2, 6));
        try testing.expect(!hk.has(hk.ctx, 1, h1, 5)); // another group
        try r.fill(0, 4, 50);
        try testing.expect(hk.fetch(hk.ctx, 0, h1, 5, &toks, 4));
        try r.fill(0, 6, 1);
        try r.expectSame(0, 4, 6);
        try testing.expectEqual(@as(u64, 1), t.snapshot().ssd_hits);
    }
    {
        // Another model (a different fingerprint) sees an empty cache, and what it saves under the very same hashes does
        // not replace the files of the first.
        const t = try r.tier(r.ssd(0), fp_b);
        defer t.destroy();
        try testing.expectEqual(@as(u64, 0), t.snapshot().ssd_files);
        const hk = t.hooks();
        try r.fill(0, 3, 77);
        hk.save(hk.ctx, 0, h1, 5, &toks, 3, false);
        try testing.expect(hk.has(hk.ctx, 0, h1, 5));
    }
    {
        const t = try r.tier(r.ssd(0), fp_a);
        defer t.destroy();
        try testing.expectEqual(@as(u64, 2), t.snapshot().ssd_files);
    }
}

fn corrupt(r: *Rig, g: u32, h: u64, at: u64, byte: u8) !void {
    var buf: [48]u8 = undefined;
    var sub: [96]u8 = undefined;
    var dir_buf: [40]u8 = undefined;
    const name = try std.fmt.bufPrint(&sub, "{s}/{s}", .{ r.modelDir(&dir_buf, fp_a), Tier.path(&buf, .{ .g = g, .h = h }, "bin") });
    var f = try r.tmp.dir.openFile(testing.io, name, .{ .mode = .read_write });
    defer f.close(testing.io);
    try f.writePositionalAll(testing.io, &.{byte}, at);
}

test "damaged, truncated and foreign files are not used" {
    const r = try Rig.create();
    defer r.destroy();
    {
        const t = try r.tier(r.ssd(0), fp_a);
        defer t.destroy();
        const hk = t.hooks();
        for ([_]u64{ h1, h2, h3 }) |h| {
            try r.fill(0, 2, @truncate(h >> 48));
            hk.save(hk.ctx, 0, h, 5, &toks, 2, false);
        }
    }
    // A flipped payload byte, a truncated file, a file that is not ours, and a stray file in the right place.
    try corrupt(r, 0, h1, 700, 0x5a);
    {
        var buf: [48]u8 = undefined;
        var sub: [96]u8 = undefined;
        var dir_buf: [40]u8 = undefined;
        const model = r.modelDir(&dir_buf, fp_a);
        const name = try std.fmt.bufPrint(&sub, "{s}/{s}", .{ model, Tier.path(&buf, .{ .g = 0, .h = h2 }, "bin") });
        var f = try r.tmp.dir.openFile(testing.io, name, .{ .mode = .read_write });
        defer f.close(testing.io);
        try f.setLength(testing.io, 1000);
        var junk: [96]u8 = undefined;
        try r.tmp.dir.writeFile(testing.io, .{ .sub_path = try std.fmt.bufPrint(&junk, "{s}/ab/junk.bin", .{model}), .data = "not a block" });
        try r.tmp.dir.writeFile(testing.io, .{ .sub_path = try std.fmt.bufPrint(&junk, "{s}/readme.txt", .{model}), .data = "hello" });
    }
    const t = try r.tier(r.ssd(0), fp_a);
    defer t.destroy();
    const hk = t.hooks();
    // The truncated file never entered the index; the flipped byte shows only when the file is read.
    try testing.expectEqual(@as(u64, 2), t.snapshot().ssd_files);
    try testing.expect(!hk.has(hk.ctx, 0, h2, 5));
    try testing.expect(hk.has(hk.ctx, 0, h1, 5) and hk.has(hk.ctx, 0, h3, 5));
    try testing.expect(!hk.fetch(hk.ctx, 0, h1, 5, &toks, 1));
    try testing.expectEqual(@as(u64, 1), t.snapshot().rejected);
    try testing.expect(!hk.has(hk.ctx, 0, h1, 5)); // dropped, and its file deleted
    try testing.expect(hk.fetch(hk.ctx, 0, h3, 5, &toks, 1));
    // Wrong tokens or parent say no, without condemning the file.
    try testing.expect(!hk.fetch(hk.ctx, 0, h3, 5, &.{ 1, 2, 3, 4 }, 1));
    try testing.expect(hk.has(hk.ctx, 0, h3, 5));
    try testing.expectEqual(@as(u64, 1), t.snapshot().rejected);
}

test "the size limit evicts the least recently used file, and a restart remembers what was used" {
    const r = try Rig.create();
    defer r.destroy();
    var one: usize = 0;
    {
        const t = try r.tier(r.ssd(0), fp_a);
        defer t.destroy();
        one = t.fileLen(0);
    }
    const hs = [_]u64{ h1, h2, h3, h1 + 1, h2 + 1 };
    {
        const t = try r.tier(r.ssd(3 * one), fp_a);
        defer t.destroy();
        const hk = t.hooks();
        try r.fill(0, 0, 3);
        for (hs[0..3]) |h| hk.save(hk.ctx, 0, h, 5, &toks, 0, false);
        try testing.expectEqual(@as(u64, 3), t.snapshot().ssd_files);
        // Use the first one, then add two more: the second and third (the oldest unused) have to go.
        try testing.expect(hk.fetch(hk.ctx, 0, hs[0], 5, &toks, 1));
        hk.save(hk.ctx, 0, hs[3], 5, &toks, 0, false);
        hk.save(hk.ctx, 0, hs[4], 5, &toks, 0, false);
        const st = t.snapshot();
        try testing.expectEqual(@as(u64, 3), st.ssd_files);
        try testing.expectEqual(@as(u64, 2), st.ssd_evictions);
        try testing.expect(st.ssd_bytes <= 3 * one);
        try testing.expect(hk.has(hk.ctx, 0, hs[0], 5) and !hk.has(hk.ctx, 0, hs[1], 5) and !hk.has(hk.ctx, 0, hs[2], 5));
        try testing.expect(hk.has(hk.ctx, 0, hs[3], 5) and hk.has(hk.ctx, 0, hs[4], 5));
    }
    {
        // A smaller limit at the next start trims the directory.
        const t = try r.tier(r.ssd(one), fp_a);
        defer t.destroy();
        try testing.expectEqual(@as(u64, 1), t.snapshot().ssd_files);
    }
    {
        // A block bigger than the whole limit is simply not kept.
        const t = try r.tier(r.ssd(one - 1), fp_a);
        defer t.destroy();
        const hk = t.hooks();
        hk.save(hk.ctx, 0, h3 + 9, 5, &toks, 0, false);
        try testing.expect(!hk.has(hk.ctx, 0, h3 + 9, 5));
    }
}

test "the RAM tier holds as many blocks as its size allows and drops the least recently used" {
    const r = try Rig.create();
    defer r.destroy();
    const probe = try r.tier(.{ .ram_bytes = 1 }, fp_a);
    const slot = probe.slot_bytes;
    probe.destroy();
    const t = try r.tier(.{ .ram_bytes = 2 * slot + slot / 2 }, fp_a);
    defer t.destroy();
    const hk = t.hooks();
    try testing.expectEqual(@as(u32, 2), t.n_slots);
    try r.fill(0, 0, 1);
    hk.save(hk.ctx, 0, h1, 5, &toks, 0, true);
    try r.fill(0, 0, 2);
    hk.save(hk.ctx, 0, h2, 5, &toks, 0, true);
    try testing.expect(hk.fetch(hk.ctx, 0, h1, 5, &toks, 1)); // h1 is now newer than h2
    try r.fill(0, 0, 3);
    hk.save(hk.ctx, 0, h3, 5, &toks, 0, true);
    try testing.expect(hk.has(hk.ctx, 0, h1, 5) and !hk.has(hk.ctx, 0, h2, 5) and hk.has(hk.ctx, 0, h3, 5));
    try r.fill(0, 4, 3);
    try testing.expect(hk.fetch(hk.ctx, 0, h3, 5, &toks, 2));
    try r.expectSame(0, 4, 2);
    // Without eviction nothing goes to RAM (the pool still has the block).
    hk.save(hk.ctx, 0, h2, 5, &toks, 0, false);
    try testing.expect(!hk.has(hk.ctx, 0, h2, 5));
    try testing.expectEqual(@as(u64, 0), t.snapshot().io_errors);
}

/// Where the files of the model with fingerprint `fp` are, in the temporary directory.
fn modelPath(r: *Rig, buf: []u8, fp: [32]u8, key: tier_mod.Key) []const u8 {
    var dir: [40]u8 = undefined;
    var name: [48]u8 = undefined;
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ r.modelDir(&dir, fp), Tier.path(&name, key, "bin") }) catch unreachable;
}

test "a file whose header names another model is ignored when the directory is scanned and refused when it is read" {
    const r = try Rig.create();
    defer r.destroy();
    try r.fill(0, 2, 9);
    {
        const t = try r.tier(r.ssd(0), fp_a);
        defer t.destroy();
        const hk = t.hooks();
        hk.save(hk.ctx, 0, h1, 5, &toks, 2, false);
    }
    // Copy the file into the directory of the other model: its header still says that it is the first model's.
    var from_buf: [96]u8 = undefined;
    var to_buf: [96]u8 = undefined;
    const key: tier_mod.Key = .{ .g = 0, .h = h1 };
    const bytes = try r.tmp.dir.readFileAlloc(testing.io, modelPath(r, &from_buf, fp_a, key), gpa_, .unlimited);
    defer gpa_.free(bytes);
    const to = modelPath(r, &to_buf, fp_b, key);
    try r.tmp.dir.createDirPath(testing.io, to[0..std.mem.findScalarLast(u8, to, '/').?]);
    try r.tmp.dir.writeFile(testing.io, .{ .sub_path = to, .data = bytes });
    {
        const t = try r.tier(r.ssd(0), fp_b);
        defer t.destroy();
        try testing.expectEqual(@as(u64, 0), t.snapshot().ssd_files);
    }
    // And a file that changes its mind about the fingerprint after the scan (its payload and checksum are fine).
    const t = try r.tier(r.ssd(0), fp_a);
    defer t.destroy();
    const hk = t.hooks();
    try testing.expect(hk.has(hk.ctx, 0, h1, 5));
    {
        var f = try r.tmp.dir.openFile(testing.io, modelPath(r, &from_buf, fp_a, key), .{ .mode = .read_write });
        defer f.close(testing.io);
        try f.writePositionalAll(testing.io, &.{0xEE}, 40); // the first byte of the fingerprint in the header
    }
    try testing.expect(!hk.fetch(hk.ctx, 0, h1, 5, &toks, 1));
    try testing.expectEqual(@as(u64, 1), t.snapshot().rejected);
}
