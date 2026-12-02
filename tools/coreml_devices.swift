// Prints the compute devices Core ML reports in this process (MLModel.availableComputeDevices,
// macOS 14). CI runs it first, to show whether its machine has a Neural Engine:
//
//     swift tools/coreml_devices.swift
import CoreML

let devices = MLModel.availableComputeDevices
print("Core ML reports \(devices.count) compute device(s):")
for device in devices {
    switch device {
    case .cpu:
        print("- CPU")
    case .gpu(let gpu):
        print("- GPU: \(gpu.metalDevice.name)")
    case .neuralEngine(let engine):
        print("- Neural Engine: \(engine.totalCoreCount) cores")
    @unknown default:
        print("- \(device)")
    }
}
