//! The listener: accepts connections and gives each one a thread. The server owns nothing of the model: it is given the
//! engine's `Service`, the tokenizer and the chat template, and speaks the OpenAI wire format for them (`http.zig`).
const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const http = @import("http.zig");
const service = @import("service.zig");
const Tokenizer = @import("../tokenizer/tokenizer.zig").Tokenizer;
const chat = @import("../tokenizer/chat.zig");

pub const api = @import("api.zig");
pub const Service = service.Service;
pub const Context = http.Context;

pub const Config = struct {
    host: []const u8 = "127.0.0.1",
    /// 0 asks the system for a free port (see `Server.port`).
    port: u16 = 8000,
    /// Connections served at once; the others are turned away with a 503.
    max_connections: u32 = 256,
};

pub const Server = struct {
    gpa: Allocator,
    ctx: http.Context,
    listener: Io.net.Server,
    address: Io.net.IpAddress,
    max_connections: u32,
    active: std.atomic.Value(u32) = .init(0),
    stopping: std.atomic.Value(bool) = .init(false),
    accept_thread: ?std.Thread = null,

    pub const Options = struct {
        template: chat.Template,
        alias: []const u8,
        max_model_len: u32,
        stop_ids: []const u32,
    };

    /// Bind the address. The service, tokenizer and `Options` strings must outlive the server.
    pub fn create(gpa: Allocator, io: Io, svc: *Service, tok: *const Tokenizer, o: Options, cfg: Config) !*Server {
        const s = try gpa.create(Server);
        errdefer gpa.destroy(s);
        const addr = try Io.net.IpAddress.parse(cfg.host, cfg.port);
        var listener = try addr.listen(io, .{ .reuse_address = true });
        errdefer listener.deinit(io);
        s.* = .{
            .gpa = gpa,
            .ctx = .{
                .gpa = gpa,
                .io = io,
                .svc = svc,
                .tok = tok,
                .template = o.template,
                .alias = o.alias,
                .created = Io.Timestamp.now(io, .real).toSeconds(),
                .max_model_len = o.max_model_len,
                .stop_ids = o.stop_ids,
            },
            .listener = listener,
            .address = listener.socket.address,
            .max_connections = cfg.max_connections,
        };
        return s;
    }

    pub fn port(s: *const Server) u16 {
        return s.address.getPort();
    }

    /// Accept connections in the calling thread until `stop`.
    pub fn run(s: *Server) void {
        const io = s.ctx.io;
        while (!s.stopping.load(.acquire)) {
            const stream = s.listener.accept(io) catch |err| {
                if (s.stopping.load(.acquire)) return;
                // Out of descriptors or a connection that went away: try again soon.
                std.log.warn("accept: {t}", .{err});
                io.sleep(.fromMilliseconds(50), .awake) catch {};
                continue;
            };
            if (s.stopping.load(.acquire)) {
                stream.close(io);
                return;
            }
            if (s.active.fetchAdd(1, .acq_rel) >= s.max_connections) {
                _ = s.active.fetchSub(1, .acq_rel);
                turnAway(s, stream);
                continue;
            }
            const t = std.Thread.spawn(.{ .stack_size = 2 << 20 }, connection, .{ s, stream }) catch {
                _ = s.active.fetchSub(1, .acq_rel);
                stream.close(io);
                continue;
            };
            t.detach();
        }
    }

    fn connection(s: *Server, stream: Io.net.Stream) void {
        defer _ = s.active.fetchSub(1, .acq_rel);
        http.serveConnection(&s.ctx, stream);
    }

    fn turnAway(s: *Server, stream: Io.net.Stream) void {
        const io = s.ctx.io;
        defer stream.close(io);
        var buf: [256]u8 = undefined;
        var w = stream.writer(io, &buf);
        w.interface.writeAll("HTTP/1.1 503 Service Unavailable\r\nconnection: close\r\ncontent-length: 0\r\n\r\n") catch return;
        w.interface.flush() catch {};
    }

    /// Accept connections on a thread of its own.
    pub fn start(s: *Server) !void {
        s.accept_thread = try std.Thread.spawn(.{}, run, .{s});
    }

    /// Stop accepting connections: wait for the accept thread to end. Connections in progress go on.
    pub fn stopAccepting(s: *Server) void {
        const io = s.ctx.io;
        s.stopping.store(true, .release);
        if (s.accept_thread) |t| {
            // A connection to ourselves wakes the blocked `accept`.
            var wake = s.address;
            if (wake.getPort() != 0) {
                if (wake.connect(io, .{ .mode = .stream })) |stream| stream.close(io) else |_| {}
            }
            t.join();
            s.accept_thread = null;
        }
    }

    /// `stopAccepting`, then wait up to `timeout_ms` for the connections in progress to end (clients that keep an idle
    /// connection open do not end it). True when all have gone. Anything that uses the server's memory must be gone
    /// before `destroy`.
    pub fn stop(s: *Server, timeout_ms: u32) bool {
        s.stopAccepting();
        const io = s.ctx.io;
        var waited: u32 = 0;
        while (s.active.load(.acquire) != 0 and waited < timeout_ms) : (waited += 5) io.sleep(.fromMilliseconds(5), .awake) catch {};
        return s.active.load(.acquire) == 0;
    }

    pub fn destroy(s: *Server) void {
        s.listener.deinit(s.ctx.io);
        s.gpa.destroy(s);
    }
};

test {
    _ = api;
    _ = @import("api_tests.zig");
    _ = service;
    _ = http;
}
