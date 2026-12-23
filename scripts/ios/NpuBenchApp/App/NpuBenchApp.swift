// SPDX-License-Identifier: MIT OR Apache-2.0
import SwiftUI
import UIKit

@main
struct NpuBenchApp: App {
    private static let launchUptime = uptimeSeconds()

    var body: some Scene {
        WindowGroup {
            ContentView(launchUptime: NpuBenchApp.launchUptime)
        }
    }
}

struct ContentView: View {
    let launchUptime: Double
    @State private var status = "Ready"
    @State private var output = ""
    @State private var fullOutput = ""
    @State private var running = false

    var body: some View {
        NavigationView {
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    Text(status).font(.footnote)
                    HStack {
                        Button("Cold") { run("cold") }
                        Button("Warm") { run("warm") }
                        Button("Sustained 300s") { run("sustained") }
                    }
                    HStack {
                        Button("Warm + Sustained") { run("warm_sustained") }
                        Button("Full Suite") { run("suite") }
                    }
                    Button("Copy JSON") {
                        UIPasteboard.general.string = fullOutput.isEmpty ? output : fullOutput
                        status = "Copied JSON to clipboard"
                    }
                    Text("Files are also saved in the app Documents folder (Files app).")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    Text(output)
                        .font(.system(.caption, design: .monospaced))
                        .textSelection(.enabled)
                }
                .padding()
                .disabled(running)
            }
            .navigationTitle("NpuBench #48")
        }
        .onAppear {
            if let mode = argValue("--mode") {
                run(mode)
            } else {
                run("cold")
            }
        }
    }

    private func argValue(_ flag: String) -> String? {
        let args = ProcessInfo.processInfo.arguments
        if let idx = args.firstIndex(of: flag), idx + 1 < args.count {
            return args[idx + 1]
        }
        return nil
    }

    private func makeOptions(mode: String) -> Options {
        var o = Options()
        if let url = Bundle.main.url(forResource: "model", withExtension: "mlpackage") {
            o.modelPath = url.path
        } else if let url = Bundle.main.url(forResource: "model", withExtension: "mlmodelc") {
            o.modelPath = url.path
        }
        if let url = Bundle.main.url(forResource: "prompt_ids", withExtension: "json") {
            o.promptIdsFile = url.path
        }
        o.mode = mode
        o.sustainedSeconds = 300.0
        o.maxSeq = 2048
        o.quantFormat = (Bundle.main.object(forInfoDictionaryKey: "NpuQuantFormat") as? String) ?? "test-fp16"
        o.commit = (Bundle.main.object(forInfoDictionaryKey: "NpuCommit") as? String) ?? "unknown"
        o.deviceLabel = "iphone_17_pro_max"
        o.processStartUptime = launchUptime
        return o
    }

    private func metadata(from result: [String: Any], energyStatus: String = "NOT_MEASURED") -> [String: Any] {
        return [
            "architecture": result["architecture"] ?? "",
            "os_version": result["os_version"] ?? "",
            "backend": "coreml",
            "compute_units": "cpuAndNeuralEngine",
            "device": result["device"] ?? "iphone_17_pro_max",
            "quantization_format": result["quantization_format"] ?? "unknown",
            "commit": result["commit"] ?? "unknown",
            "energy_status": energyStatus,
        ]
    }

    private func run(_ mode: String) {
        if running { return }
        let opts = makeOptions(mode: mode)
        let optsWarm = makeOptions(mode: "warm")
        let optsSustained = makeOptions(mode: "sustained")
        running = true
        UIApplication.shared.isIdleTimerDisabled = true
        status = "Running \(mode)..."
        DispatchQueue.global(qos: .userInitiated).async {
            var payload: [String: Any]
            do {
                if mode == "suite" {
                    let cold = try runBenchmark(opts)
                    let warm = try runBenchmark(optsWarm)
                    let sustained = try runBenchmark(optsSustained)
                    payload = [
                        "metadata": self.metadata(from: cold, energyStatus: String(describing: sustained["energy_status"] ?? "NOT_MEASURED")),
                        "cold": cold,
                        "warm": warm,
                        "sustained": sustained,
                    ]
                } else if mode == "warm_sustained" {
                    let warm = try runBenchmark(optsWarm)
                    let sustained = try runBenchmark(optsSustained)
                    payload = [
                        "metadata": self.metadata(from: warm, energyStatus: String(describing: sustained["energy_status"] ?? "NOT_MEASURED")),
                        "warm": warm,
                        "sustained": sustained,
                    ]
                } else {
                    payload = try runBenchmark(opts)
                }
                let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
                let text = String(data: data, encoding: .utf8) ?? "{}"
                if let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first {
                    try? data.write(to: docs.appendingPathComponent("npu_bench_\(mode).json"))
                }
                print(text)
                DispatchQueue.main.async {
                    self.fullOutput = text
                    self.output = text.count > 8000
                        ? String(text.prefix(8000)) + "\n... truncated preview (\(text.count) chars total; full JSON saved in Documents)"
                        : text
                    self.status = "Done: \(mode)"
                    self.running = false
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            } catch {
                DispatchQueue.main.async {
                    self.output = "ERROR: \(error)"
                    self.status = "Failed"
                    self.running = false
                    UIApplication.shared.isIdleTimerDisabled = false
                }
            }
        }
    }
}
