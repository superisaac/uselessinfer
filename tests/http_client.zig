//! A small HTTP/1.1 client for the server tests: requests over a loopback socket, responses framed by content length, by
//! chunks or by the end of the connection.
const std = @import("std");

const testing = std.testing;
const gpa = testing.allocator;
const Io = std.Io;
const Value = std.json.Value;

pub fn connect(port: u16) !Io.net.Stream {
    const addr = try Io.net.IpAddress.parse("127.0.0.1", port);
    return addr.connect(testing.io, .{ .mode = .stream });
}

pub const Response = struct {
    status: u16,
    head: []u8,
    body: []u8,

    pub fn deinit(r: Response) void {
        gpa.free(r.head);
        gpa.free(r.body);
    }

    pub fn header(r: Response, name: []const u8) ?[]const u8 {
        var lines = std.mem.splitSequence(u8, r.head, "\r\n");
        _ = lines.next();
        while (lines.next()) |line| {
            const colon = std.mem.findScalar(u8, line, ':') orelse continue;
            if (std.ascii.eqlIgnoreCase(line[0..colon], name)) return std.mem.trim(u8, line[colon + 1 ..], " ");
        }
        return null;
    }

    pub fn json(r: Response, arena: std.mem.Allocator) !Value {
        return std.json.parseFromSliceLeaky(Value, arena, r.body, .{});
    }
};

pub const Conn = struct {
    stream: Io.net.Stream,
    reader: Io.net.Stream.Reader,
    writer: Io.net.Stream.Writer,
    rbuf: [8192]u8 = undefined,
    wbuf: [8192]u8 = undefined,

    pub fn init(c: *Conn, stream: Io.net.Stream) void {
        c.stream = stream;
        c.reader = stream.reader(testing.io, &c.rbuf);
        c.writer = stream.writer(testing.io, &c.wbuf);
    }

    pub fn close(c: *Conn) void {
        c.stream.close(testing.io);
    }

    pub fn send(c: *Conn, bytes: []const u8) !void {
        try c.writer.interface.writeAll(bytes);
        try c.writer.interface.flush();
    }

    pub fn line(c: *Conn) ![]u8 {
        const l = try c.reader.interface.takeDelimiterInclusive('\n');
        return l;
    }

    pub fn sendRequest(c: *Conn, method: []const u8, path: []const u8, body: ?[]const u8, close_after: bool) !void {
        var head: [512]u8 = undefined;
        const text = try std.fmt.bufPrint(&head, "{s} {s} HTTP/1.1\r\nhost: localhost\r\nconnection: {s}\r\ncontent-type: application/json\r\ncontent-length: {d}\r\n\r\n", .{
            method, path, if (close_after) "close" else "keep-alive", if (body) |b| b.len else 0,
        });
        try c.send(text);
        if (body) |b| try c.send(b);
    }

    /// The head of the next response: status and the head's text.
    pub fn readHead(c: *Conn) !Response {
        var head: std.ArrayList(u8) = .empty;
        errdefer head.deinit(gpa);
        while (true) {
            const l = try c.line();
            try head.appendSlice(gpa, l);
            if (l.len == 2 and l[0] == '\r') break;
        }
        const status = try std.fmt.parseInt(u16, head.items[9..12], 10);
        return .{ .status = status, .head = try head.toOwnedSlice(gpa), .body = &.{} };
    }

    /// The next whole response, framed by content length, chunks or the end of the connection.
    pub fn readResponse(c: *Conn) !Response {
        var r = try c.readHead();
        errdefer gpa.free(r.head);
        if (r.header("content-length")) |len| {
            r.body = try c.reader.interface.readAlloc(gpa, try std.fmt.parseInt(usize, len, 10));
        } else if (r.header("transfer-encoding")) |te| {
            try testing.expect(std.ascii.eqlIgnoreCase(te, "chunked"));
            var body: std.ArrayList(u8) = .empty;
            errdefer body.deinit(gpa);
            while (true) {
                const size_line = try c.line();
                const n = try std.fmt.parseInt(usize, std.mem.trim(u8, size_line, "\r\n"), 16);
                if (n == 0) {
                    _ = try c.line(); // the empty line after the last chunk
                    break;
                }
                const chunk = try c.reader.interface.readAlloc(gpa, n);
                defer gpa.free(chunk);
                try body.appendSlice(gpa, chunk);
                _ = try c.line(); // the CRLF after the data
            }
            r.body = try body.toOwnedSlice(gpa);
        } else {
            r.body = try c.reader.interface.allocRemaining(gpa, .unlimited);
        }
        return r;
    }
};

/// One request on a fresh connection.
pub fn call(port: u16, method: []const u8, path: []const u8, body: ?[]const u8) !Response {
    var c: Conn = undefined;
    c.init(try connect(port));
    defer c.close();
    try c.sendRequest(method, path, body, true);
    return c.readResponse();
}
