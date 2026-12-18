//! The tiers behind the prefix cache: where a cached block goes when the pool needs its memory, and where it can be
//! brought back from. A RAM tier keeps copies of evicted blocks in host memory; an SSD tier keeps one file per block,
//! survives restarts, and is bounded in size with the least recently used file going first.
//!
//! A file is `<dir>/<fingerprint>/<hh>/<hash>-g<group>.bin`, `hh` being the top byte of the hash and the fingerprint the
//! first 8 bytes of the model's (so models that share a directory keep apart): a header (magic, version, group, block
//! size, element types, the hash and the parent hash, the whole fingerprint of the model and the cache layout, the
//! payload length and its checksum), the block's token ids, and the payload, which is the block's K and V bytes layer
//! after layer (`Store.readBlock`). The size limit counts the files of this model only. A file is written under a temporary name and renamed into place. At start the directory is
//! scanned and every file whose header fits this model and cache layout enters the index; the rest is ignored, never
//! trusted: a read checks the size, the header, the tokens and the checksum again before a byte reaches the cache.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const cache = @import("cache.zig");
const spec = @import("spec.zig");
const Store = @import("store.zig").Store;
const Lru = @import("lru.zig").Lru;

const log = std.log.scoped(.tier);

const magic = "UINFVBLK";
const version: u16 = 1;
/// Bytes of a file's header before the token ids.
const fixed_len = 88;

pub const Key = struct { g: u32, h: u64 };
const SsdEntry = struct { parent: u64 };
const RamEntry = struct { slot: u32, parent: u64 };

pub const Stats = struct {
    ram_hits: u64 = 0,
    ram_saves: u64 = 0,
    ssd_hits: u64 = 0,
    ssd_writes: u64 = 0,
    ssd_write_bytes: u64 = 0,
    ssd_read_bytes: u64 = 0,
    /// Files removed to stay within the size limit.
    ssd_evictions: u64 = 0,
    /// Files that failed their checks when read, and were dropped.
    rejected: u64 = 0,
    io_errors: u64 = 0,
    /// What the tiers hold now.
    ram_blocks: u64 = 0,
    ssd_files: u64 = 0,
    ssd_bytes: u64 = 0,
};

const Header = struct {
    group: u32,
    block_size: u32,
    dtype_k: u8,
    dtype_v: u8,
    hash: u64,
    parent: u64,
    fingerprint: [32]u8,
    payload_len: u64,
    checksum: u64,

    fn encode(h: Header, out: *[fixed_len]u8) void {
        @memset(out, 0);
        @memcpy(out[0..8], magic);
        std.mem.writeInt(u16, out[8..10], version, .little);
        std.mem.writeInt(u32, out[12..16], h.group, .little);
        std.mem.writeInt(u32, out[16..20], h.block_size, .little);
        out[20] = h.dtype_k;
        out[21] = h.dtype_v;
        std.mem.writeInt(u64, out[24..32], h.hash, .little);
        std.mem.writeInt(u64, out[32..40], h.parent, .little);
        @memcpy(out[40..72], &h.fingerprint);
        std.mem.writeInt(u64, out[72..80], h.payload_len, .little);
        std.mem.writeInt(u64, out[80..88], h.checksum, .little);
    }

    fn decode(in: *const [fixed_len]u8) error{BadHeader}!Header {
        if (!std.mem.eql(u8, in[0..8], magic) or std.mem.readInt(u16, in[8..10], .little) != version) return error.BadHeader;
        return .{
            .group = std.mem.readInt(u32, in[12..16], .little),
            .block_size = std.mem.readInt(u32, in[16..20], .little),
            .dtype_k = in[20],
            .dtype_v = in[21],
            .hash = std.mem.readInt(u64, in[24..32], .little),
            .parent = std.mem.readInt(u64, in[32..40], .little),
            .fingerprint = in[40..72].*,
            .payload_len = std.mem.readInt(u64, in[72..80], .little),
            .checksum = std.mem.readInt(u64, in[80..88], .little),
        };
    }
};

pub const Tier = struct {
    gpa: Allocator,
    io: Io,
    store: *const Store,
    plan: *const spec.Plan,
    fingerprint: [32]u8,
    dir: ?Io.Dir,
    ssd_max_bytes: u64,
    ssd: Lru(Key, SsdEntry),
    ssd_bytes: u64 = 0,
    ram: Lru(Key, RamEntry),
    /// `n_slots` slots of `slot_bytes` for the payloads of the RAM tier, and the token ids that go with each.
    ram_slab: []u8,
    ram_tokens: []u32,
    ram_free: std.ArrayList(u32),
    n_slots: u32,
    slot_bytes: usize,
    /// The image of a file: header, tokens, payload (of the largest group). Blocks are staged here.
    scratch: []u8,
    stats: Stats = .{},

    pub const Error = Allocator.Error || error{ InvalidArgument, Io };

    /// `ram_bytes` and `ssd_dir` of `cfg` choose the tiers; `store` and `plan` must outlive the tier.
    pub fn create(gpa: Allocator, io: Io, store: *const Store, plan: *const spec.Plan, fingerprint: [32]u8, cfg: spec.KVConfig.Tier) Error!*Tier {
        const bs = plan.groups[0].block_size;
        var slot_bytes: usize = 0;
        for (plan.groups) |g| {
            if (g.block_size != bs) return error.InvalidArgument;
            slot_bytes = @max(slot_bytes, @as(usize, @intCast(g.block_bytes)));
        }
        const n_slots: usize = if (cfg.ram_bytes == 0) 0 else @min(cfg.ram_bytes / slot_bytes, std.math.maxInt(u32));
        const t = try gpa.create(Tier);
        errdefer gpa.destroy(t);
        const slab = try gpa.alloc(u8, n_slots * slot_bytes);
        errdefer gpa.free(slab);
        const tokens = try gpa.alloc(u32, n_slots * bs);
        errdefer gpa.free(tokens);
        var free = try std.ArrayList(u32).initCapacity(gpa, n_slots);
        errdefer free.deinit(gpa);
        for (0..n_slots) |i| free.appendAssumeCapacity(@intCast(n_slots - 1 - i)); // slot 0 first
        const scratch = try gpa.alloc(u8, fixed_len + @as(usize, bs) * 4 + slot_bytes);
        errdefer gpa.free(scratch);
        t.* = .{
            .gpa = gpa,
            .io = io,
            .store = store,
            .plan = plan,
            .fingerprint = fingerprint,
            .dir = null,
            .ssd_max_bytes = cfg.ssd_max_bytes,
            .ssd = .init(gpa),
            .ram = .init(gpa),
            .ram_slab = slab,
            .ram_tokens = tokens,
            .ram_free = free,
            .n_slots = @intCast(n_slots),
            .slot_bytes = slot_bytes,
            .scratch = scratch,
        };
        errdefer t.ssd.deinit();
        errdefer t.ram.deinit();
        if (cfg.ssd_dir) |base| {
            const dir_path = try std.fmt.allocPrint(gpa, "{s}/{x}", .{ base, fingerprint[0..8] });
            defer gpa.free(dir_path);
            const cwd = Io.Dir.cwd();
            cwd.createDirPath(io, dir_path) catch |err| {
                log.warn("cannot create the cache directory '{s}': {t}", .{ dir_path, err });
                return error.Io;
            };
            t.dir = cwd.openDir(io, dir_path, .{ .iterate = true }) catch |err| {
                log.warn("cannot open the cache directory '{s}': {t}", .{ dir_path, err });
                return error.Io;
            };
            errdefer t.dir.?.close(io);
            try t.scan();
        }
        return t;
    }

    pub fn destroy(t: *Tier) void {
        const gpa = t.gpa;
        if (t.dir) |d| d.close(t.io);
        t.ssd.deinit();
        t.ram.deinit();
        t.ram_free.deinit(gpa);
        gpa.free(t.scratch);
        gpa.free(t.ram_tokens);
        gpa.free(t.ram_slab);
        gpa.destroy(t);
    }

    pub fn hooks(t: *Tier) cache.Hooks {
        return .{ .ctx = t, .has = hasHook, .fetch = fetchHook, .save = saveHook, .persistent = t.dir != null };
    }

    pub fn snapshot(t: *const Tier) Stats {
        var s = t.stats;
        s.ram_blocks = t.ram.count();
        s.ssd_files = t.ssd.count();
        s.ssd_bytes = t.ssd_bytes;
        return s;
    }

    fn blockSize(t: *const Tier) usize {
        return t.plan.groups[0].block_size;
    }

    fn payloadOff(t: *const Tier) usize {
        return fixed_len + t.blockSize() * 4;
    }

    pub fn fileLen(t: *const Tier, g: usize) usize {
        return t.payloadOff() + @as(usize, @intCast(t.plan.groups[g].block_bytes));
    }

    /// `<hh>/<hash>-g<group>` (and `.bin` or `.tmp`) of a block.
    pub fn path(buf: []u8, key: Key, ext: []const u8) []const u8 {
        return std.fmt.bufPrint(buf, "{x:0>2}/{x:0>16}-g{d}.{s}", .{ @as(u8, @truncate(key.h >> 56)), key.h, key.g, ext }) catch unreachable;
    }

    // ---- the files ----

    const Found = struct { key: Key, parent: u64, mtime: i96 };

    /// Index the usable files of the directory, least recently modified first.
    fn scan(t: *Tier) Error!void {
        var found: std.ArrayList(Found) = .empty;
        defer found.deinit(t.gpa);
        const dir = t.dir.?;
        var top = dir.iterate();
        while (top.next(t.io) catch return error.Io) |e| {
            if (e.kind != .directory or e.name.len != 2) continue;
            var sub = dir.openDir(t.io, e.name, .{ .iterate = true }) catch continue;
            defer sub.close(t.io);
            var it = sub.iterate();
            while (true) {
                const f = (it.next(t.io) catch break) orelse break;
                if (f.kind != .file) continue;
                if (t.scanFile(sub, e.name, f.name)) |x| try found.append(t.gpa, x);
            }
        }
        std.mem.sort(Found, found.items, {}, struct {
            fn less(_: void, a: Found, b: Found) bool {
                return a.mtime < b.mtime;
            }
        }.less);
        for (found.items) |x| {
            try t.ssd.put(x.key, .{ .parent = x.parent });
            t.ssd_bytes += t.fileLen(x.key.g);
        }
        t.makeRoom(0);
        if (t.ssd.count() > 0) log.info("{d} cached blocks ({d:.1} MiB) found in the cache directory", .{ t.ssd.count(), @as(f64, @floatFromInt(t.ssd_bytes)) / (1 << 20) });
    }

    fn scanFile(t: *Tier, sub: Io.Dir, hh: []const u8, name: []const u8) ?Found {
        if (name.len < 22 or !std.mem.endsWith(u8, name, ".bin") or name[16] != '-' or name[17] != 'g') return null;
        const hash = std.fmt.parseInt(u64, name[0..16], 16) catch return null;
        const group = std.fmt.parseInt(u32, name[18 .. name.len - 4], 10) catch return null;
        var want: [48]u8 = undefined;
        if (!std.mem.eql(u8, path(&want, .{ .g = group, .h = hash }, "bin")[3..], name) or !std.mem.eql(u8, want[0..2], hh)) return null;
        var f = sub.openFile(t.io, name, .{}) catch return null;
        defer f.close(t.io);
        const st = f.stat(t.io) catch return null;
        var buf: [fixed_len]u8 = undefined;
        if ((f.readPositionalAll(t.io, &buf, 0) catch return null) != fixed_len) return null;
        const h = Header.decode(&buf) catch return null;
        if (h.group != group or h.hash != hash or h.group >= t.plan.groups.len) return null;
        const g = t.plan.groups[h.group];
        if (h.block_size != g.block_size or h.dtype_k != @intFromEnum(t.plan.dtype_k) or h.dtype_v != @intFromEnum(t.plan.dtype_v)) return null;
        if (h.payload_len != g.block_bytes or !std.mem.eql(u8, &h.fingerprint, &t.fingerprint)) return null;
        if (st.size != t.fileLen(h.group)) return null;
        return .{ .key = .{ .g = group, .h = hash }, .parent = h.parent, .mtime = st.mtime.nanoseconds };
    }

    /// Evict files until `extra` more bytes fit in the size limit.
    fn makeRoom(t: *Tier, extra: u64) void {
        if (t.ssd_max_bytes == 0) return;
        while (t.ssd_bytes + extra > t.ssd_max_bytes) {
            const old = t.ssd.popOldest() orelse return;
            t.dropFile(old.key);
            t.stats.ssd_evictions += 1;
        }
    }

    /// The file of `key` is gone from the index: remove it from the disk too.
    fn dropFile(t: *Tier, key: Key) void {
        t.ssd_bytes -|= t.fileLen(key.g);
        var buf: [48]u8 = undefined;
        t.dir.?.deleteFile(t.io, path(&buf, key, "bin")) catch {};
    }

    fn writeSsd(t: *Tier, key: Key, parent: u64, tokens: []const u32) void {
        const dir = t.dir.?;
        const g = t.plan.groups[key.g];
        const len = t.fileLen(key.g);
        if (t.ssd_max_bytes != 0 and len > t.ssd_max_bytes) return;
        const payload = t.scratch[t.payloadOff()..][0 .. len - t.payloadOff()];
        const head: Header = .{
            .group = key.g,
            .block_size = g.block_size,
            .dtype_k = @intFromEnum(t.plan.dtype_k),
            .dtype_v = @intFromEnum(t.plan.dtype_v),
            .hash = key.h,
            .parent = parent,
            .fingerprint = t.fingerprint,
            .payload_len = g.block_bytes,
            .checksum = std.hash.Wyhash.hash(0, payload),
        };
        head.encode(t.scratch[0..fixed_len]);
        for (tokens, 0..) |tok, i| std.mem.writeInt(u32, t.scratch[fixed_len + i * 4 ..][0..4], tok, .little);
        var name: [48]u8 = undefined;
        var tmp: [48]u8 = undefined;
        const final = path(&name, key, "bin");
        const part = path(&tmp, key, "tmp");
        dir.createDirPath(t.io, final[0..2]) catch return t.fail("create directory", error.Io);
        var f = dir.createFile(t.io, part, .{}) catch return t.fail("create file", error.Io);
        f.writePositionalAll(t.io, t.scratch[0..len], 0) catch {
            f.close(t.io);
            dir.deleteFile(t.io, part) catch {};
            return t.fail("write", error.Io);
        };
        f.close(t.io);
        t.makeRoom(len);
        dir.rename(part, dir, final, t.io) catch {
            dir.deleteFile(t.io, part) catch {};
            return t.fail("rename", error.Io);
        };
        t.ssd.put(key, .{ .parent = parent }) catch {
            dir.deleteFile(t.io, final) catch {};
            return;
        };
        t.ssd_bytes += len;
        t.stats.ssd_writes += 1;
        t.stats.ssd_write_bytes += len;
    }

    fn fail(t: *Tier, what: []const u8, err: anyerror) void {
        if (t.stats.io_errors == 0) log.warn("cache directory: cannot {s}: {t}", .{ what, err });
        t.stats.io_errors += 1;
    }

    /// Read the file of `key` into the block, after checking all of it. False for a miss; a file that is not what the
    /// index said is dropped.
    fn readSsd(t: *Tier, key: Key, parent: u64, tokens: []const u32, block: u32) bool {
        const e = t.ssd.get(key) orelse return false;
        if (e.parent != parent) return false;
        const dir = t.dir.?;
        const g = t.plan.groups[key.g];
        const len = t.fileLen(key.g);
        var name: [48]u8 = undefined;
        var f = dir.openFile(t.io, path(&name, key, "bin"), .{}) catch return t.reject(key);
        defer f.close(t.io);
        const n = f.readPositionalAll(t.io, t.scratch[0..len], 0) catch return t.reject(key);
        if (n != len) return t.reject(key);
        const head = Header.decode(t.scratch[0..fixed_len]) catch return t.reject(key);
        const payload = t.scratch[t.payloadOff()..][0 .. len - t.payloadOff()];
        if (head.group != key.g or head.hash != key.h or head.block_size != g.block_size or head.payload_len != g.block_bytes or
            !std.mem.eql(u8, &head.fingerprint, &t.fingerprint) or head.checksum != std.hash.Wyhash.hash(0, payload)) return t.reject(key);
        // Not an error of the file: another block with the same hash, which the checks of the cache rule out.
        if (head.parent != parent) return false;
        for (tokens, 0..) |tok, i| if (std.mem.readInt(u32, t.scratch[fixed_len + i * 4 ..][0..4], .little) != tok) return false;
        t.store.writeBlock(g.layers, block, payload) catch return false;
        t.ssd.touch(key);
        f.setTimestampsNow(t.io) catch {};
        t.stats.ssd_hits += 1;
        t.stats.ssd_read_bytes += len;
        return true;
    }

    fn reject(t: *Tier, key: Key) bool {
        _ = t.ssd.remove(key);
        t.dropFile(key);
        t.stats.rejected += 1;
        return false;
    }

    // ---- RAM ----

    fn ramPut(t: *Tier, key: Key, parent: u64, tokens: []const u32, payload: []const u8) void {
        if (t.n_slots == 0) return;
        const bs = t.blockSize();
        const slot: u32 = if (t.ram_free.pop()) |s| s else t.ram.popOldest().?.val.slot;
        @memcpy(t.ram_slab[@as(usize, slot) * t.slot_bytes ..][0..payload.len], payload);
        @memcpy(t.ram_tokens[@as(usize, slot) * bs ..][0..bs], tokens);
        t.ram.put(key, .{ .slot = slot, .parent = parent }) catch {
            t.ram_free.appendAssumeCapacity(slot);
            return;
        };
        t.stats.ram_saves += 1;
    }

    fn readRam(t: *Tier, key: Key, parent: u64, tokens: []const u32, block: u32) bool {
        const e = t.ram.get(key) orelse return false;
        const bs = t.blockSize();
        if (e.parent != parent or !std.mem.eql(u32, t.ram_tokens[@as(usize, e.slot) * bs ..][0..bs], tokens)) return false;
        const g = t.plan.groups[key.g];
        t.store.writeBlock(g.layers, block, t.ram_slab[@as(usize, e.slot) * t.slot_bytes ..][0..@intCast(g.block_bytes)]) catch return false;
        t.ram.touch(key);
        t.stats.ram_hits += 1;
        return true;
    }

    // ---- the hooks of the cache ----

    fn hasHook(ctx: *anyopaque, g: usize, h: u64, parent: u64) bool {
        const t: *Tier = @ptrCast(@alignCast(ctx));
        const key: Key = .{ .g = @intCast(g), .h = h };
        if (t.ram.get(key)) |e| if (e.parent == parent) return true;
        if (t.ssd.get(key)) |e| if (e.parent == parent) return true;
        return false;
    }

    fn fetchHook(ctx: *anyopaque, g: usize, h: u64, parent: u64, tokens: []const u32, block: u32) bool {
        const t: *Tier = @ptrCast(@alignCast(ctx));
        const key: Key = .{ .g = @intCast(g), .h = h };
        return t.readRam(key, parent, tokens, block) or (t.dir != null and t.readSsd(key, parent, tokens, block));
    }

    fn saveHook(ctx: *anyopaque, g: usize, h: u64, parent: u64, tokens: []const u32, block: u32, evicting: bool) void {
        const t: *Tier = @ptrCast(@alignCast(ctx));
        const key: Key = .{ .g = @intCast(g), .h = h };
        const want_ram = evicting and t.n_slots > 0 and !t.ram.contains(key);
        const want_ssd = t.dir != null and !t.ssd.contains(key);
        if (!want_ram and !want_ssd) return;
        const gr = t.plan.groups[g];
        const payload = t.scratch[t.payloadOff()..][0..@intCast(gr.block_bytes)];
        t.store.readBlock(gr.layers, block, payload) catch return t.fail("read the cache", error.Io);
        if (want_ram) t.ramPut(key, parent, tokens, payload);
        if (want_ssd) t.writeSsd(key, parent, tokens);
    }
};
