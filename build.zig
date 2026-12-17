const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Backend and kernel switches (see docs/plans/initiative.md, section 6).
    const is_macos = target.result.os.tag == .macos;
    const metal = b.option(bool, "metal", "Enable the Metal backend (macOS only)") orelse is_macos;
    const simd = b.option(bool, "simd", "Compile SIMD kernels into the CPU backend") orelse true;
    const cuda = b.option(bool, "cuda", "Reserved: CUDA backend stub (not implemented)") orelse false;
    if (metal and !is_macos) std.process.fatal("-Dmetal requires a macOS target", .{});

    const opts = b.addOptions();
    opts.addOption(bool, "metal", metal);
    opts.addOption(bool, "simd", simd);
    opts.addOption(bool, "cuda", cuda);

    const mod = b.addModule("uselessinfer", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addOptions("build_options", opts);
    if (metal) {
        // The Objective-C shim over Metal; Zig declares its functions itself, so nothing else is needed.
        mod.addCSourceFile(.{ .file = b.path("src/backend/metal/shim.m"), .flags = &.{"-fobjc-arc"} });
        mod.linkFramework("Metal", .{});
        mod.linkFramework("Foundation", .{});
        mod.link_libc = true;
    }

    const exe = b.addExecutable(.{
        .name = "uselessinfer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "uselessinfer", .module = mod }},
        }),
    });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    b.step("run", "Run the CLI (arguments after --)").dependOn(&run_cmd.step);

    const test_filters = b.option([]const []const u8, "test-filter", "Run only the tests whose name contains this (repeatable)") orelse &.{};
    const test_step = b.step("test", "Run unit tests");
    for ([_]*std.Build.Module{ mod, exe.root_module }) |m| {
        const t = b.addTest(.{ .root_module = m, .filters = test_filters });
        test_step.dependOn(&b.addRunArtifact(t).step);
    }

    const integration = b.addTest(.{ .root_module = b.createModule(.{
        .root_source_file = b.path("tests/all.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "uselessinfer", .module = mod }},
    }), .filters = test_filters });
    test_step.dependOn(&b.addRunArtifact(integration).step);

    const fmt_paths: []const []const u8 = &.{ "src", "tests", "build.zig", "build.zig.zon" };
    b.step("fmt", "Format all Zig sources").dependOn(&b.addFmt(.{ .paths = fmt_paths }).step);
    b.step("fmt-check", "Check Zig formatting (CI)").dependOn(&b.addFmt(.{ .paths = fmt_paths, .check = true }).step);
}
