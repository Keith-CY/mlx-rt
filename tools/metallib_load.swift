// Gives a shader library file's bytes to Metal the way MLX does with the embedded library
// (`newLibraryWithData:error:`) and says what Metal answers: the number of functions, or the
// error. For asking a system whether it takes a library built for another macOS.
//
//   xcrun swiftc -O tools/metallib_load.swift -o metallib_load
//   ./metallib_load mlx.metallib
import Foundation
import Metal

guard CommandLine.arguments.count == 2 else {
    print("usage: metallib_load <file.metallib>")
    exit(2)
}
guard let device = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(1)
}
let bytes = try Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
let data = bytes.withUnsafeBytes { DispatchData(bytes: $0) }
let system = ProcessInfo.processInfo.operatingSystemVersionString
do {
    let library = try device.makeLibrary(data: data as __DispatchData)
    print("\(device.name), macOS \(system): \(bytes.count) bytes, \(library.functionNames.count) functions")
} catch {
    print("\(device.name), macOS \(system): \(bytes.count) bytes, refused: \(error.localizedDescription)")
    exit(1)
}
