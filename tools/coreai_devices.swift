// Prints the compute units Core AI reports in this process (ComputeUnitKind.availableKinds, macOS
// 27), and the device architecture its compiled models are named after. CI runs it first, to show
// what its virtual machine has:
//
//     swift tools/coreai_devices.swift
import CoreAI

if #available(macOS 27, *) {
    let kinds = ComputeUnitKind.availableKinds
    print("Core AI reports \(kinds.count) compute unit kind(s):")
    for kind in [ComputeUnitKind.cpu, .gpu, .neuralEngine] where kinds.contains(kind) {
        print("- \(kind)")
    }
    print("Device architecture: \(AIModel.deviceArchitectureName)")
} else {
    print("Core AI needs macOS 27 or later")
}
