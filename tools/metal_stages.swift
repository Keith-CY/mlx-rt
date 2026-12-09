// The two stages of a kernel compiled from source, timed apart: Metal source to a library
// (`makeLibrary(source:options:)`) and a function of the library to a compute pipeline
// (`makeComputePipelineState(function:)`). MLX does both the first time a kernel compiled at run
// time is used; this tells which of the two a later process finds already done.
//
//   xcrun swiftc -O tools/metal_stages.swift -o metal_stages
//   ./metal_stages 123456     # twice: the second process has the first one's work on disk, or not
//
// Prints one line of JSON, the times in ms. `again` is the same source compiled a second time in
// the same process.
import Foundation
import Metal

func ms(_ body: () throws -> Void) rethrows -> Double {
    let start = DispatchTime.now().uptimeNanoseconds
    try body()
    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
}

let salt = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "0"
let source = """
#include <metal_stdlib>
using namespace metal;
kernel void stages(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                   uint3 thread_position_in_grid [[thread_position_in_grid]]) {
    uint i = thread_position_in_grid.x;
    float v = x[i];
    float s = \(salt).0f / 1000000.0f;
    for (int k = 0; k < 8; k++) {
        v = sin(v) * cos(v + s) + sqrt(fabs(v) + 1.0f);
    }
    y[i] = v + \(salt).0f;
}
"""

guard let device = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(1)
}
var fields: [String] = ["\"gpu\": \"\(device.name)\"", "\"salt\": \(salt)"]
for round in ["first", "again"] {
    var library: MTLLibrary!
    let libraryTime = try ms { library = try device.makeLibrary(source: source, options: nil) }
    let function = library.makeFunction(name: "stages")!
    let pipelineTime = try ms { _ = try device.makeComputePipelineState(function: function) }
    fields.append(String(format: "\"library_%@\": %.2f, \"pipeline_%@\": %.2f", round, libraryTime, round, pipelineTime))
}
print("{" + fields.joined(separator: ", ") + "}")
