// Prints where Core ML plans to run each operation of an ML program (MLComputePlan, macOS 14.4):
// for each compute unit setting, the operations by type and preferred device, and the share of
// the estimated cost on each device. The evidence that a model runs on the Neural Engine:
//
//     swift tools/coreml_compute_plan.swift <model.mlpackage | model.mlmodelc> ...
import CoreML
import Foundation

func device(_ device: MLComputeDevice?) -> String {
    switch device {
    case .cpu: return "CPU"
    case .gpu: return "GPU"
    case .neuralEngine: return "Neural Engine"
    case nil: return "none"
    @unknown default: return "other"
    }
}

func operations(_ block: MLModelStructure.Program.Block) -> [MLModelStructure.Program.Operation] {
    block.operations.flatMap { [$0] + $0.blocks.flatMap(operations) }
}

func report(_ path: String) async throws {
    var url = URL(fileURLWithPath: path)
    if url.pathExtension != "mlmodelc" {
        url = try await MLModel.compileModel(at: url)
    }
    let settings: [(String, MLComputeUnits)] = [("cpuOnly", .cpuOnly), ("cpuAndNeuralEngine", .cpuAndNeuralEngine)]
    for (name, units) in settings {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
        guard case .program(let program) = plan.modelStructure, let main = program.functions["main"] else {
            print("\(path) \(name): not an ML program")
            continue
        }
        var counts: [String: Int] = [:]
        var cost: [String: Double] = [:]
        for operation in operations(main.block) {
            guard let usage = plan.deviceUsage(for: operation) else { continue }
            let preferred = device(usage.preferred)
            counts["\(operation.operatorName) on \(preferred)", default: 0] += 1
            cost[preferred, default: 0] += plan.estimatedCost(of: operation)?.weight ?? 0
        }
        print("\(path) \(name):")
        for (key, count) in counts.sorted(by: { $0.key < $1.key }) {
            print("  \(count) \(key)")
        }
        for (key, share) in cost.sorted(by: { $0.key < $1.key }) {
            print("  estimated cost on \(key): \(String(format: "%.3f", share))")
        }
    }
}

for path in CommandLine.arguments.dropFirst() {
    try await report(path)
}
