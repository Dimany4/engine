// SPDX-License-Identifier: MIT OR Apache-2.0
// Bounty #48 (HIP-1346) on-device Core ML benchmark driver for iPhone.
//
// Canonical Core ML export contract consumed by this driver
// (see docs/research/hip-1346-npu-48/EXPORT_PATH_SPEC.md):
//   inputs:  input_ids   int32 [1, seq]
//            position_ids int32 [1, seq] (optional if absent from model)
//            kv_in_*      optional carried KV/cache buffers (zero-initialised
//                         from the model's input constraint on first step;
//                         carried from a matching kv_out_* / in->out output)
//   outputs: logits      float32 [1, vocab] or [1, seq, vocab]
//            kv_out_*     optional cache outputs carried into the next step
//
// Measurement modes:
//   cold       app launch -> model load -> first generated token
//   warm       load + one warmup token, then 20 measured decode steps
//   sustained  warmup, then decode for --sustained-seconds (default 300 s)
//
// Energy on iOS is not readable from an app sandbox: supply --energy-total-j or
// --energy-json produced by Xcode Instruments / MetricKit power measurement;
// otherwise energy_per_token_j is reported as null (EXTERNAL_INSTRUMENT_REQUIRED).
//
// Build: add this file to an iOS app target (requires Core ML + Foundation).
// The host script scripts/iphone_npu_bench.py launches the app with
// `xcrun devicectl device process launch --console ...` and captures the JSON
// printed to stdout. No performance number is fabricated by this driver.

import CoreML
import Darwin
import Foundation

struct Options {
    var modelPath: String = ""
    var mode: String = "sustained"
    var promptIdsFile: String = ""
    var sustainedSeconds: Double = 300.0
    var maxNewTokens: Int = 0
    var maxSeq: Int = 2048
    var quantFormat: String = "unknown"
    var commit: String = "unknown"
    var deviceLabel: String = "iphone_17_pro_max"
    var energyTotalJ: Double?
    var energyJSON: String = ""
    var warmSteps: Int = 20
    var outPath: String = ""
    var processStartUptime: Double = 0.0

    static func parse(_ args: [String]) -> Options {
        var o = Options()
        var i = 0
        while i < args.count {
            let a = args[i]
            func next() -> String {
                i += 1
                return i < args.count ? args[i] : ""
            }
            switch a {
            case "--model": o.modelPath = next()
            case "--mode": o.mode = next()
            case "--prompt-ids-file": o.promptIdsFile = next()
            case "--sustained-seconds": o.sustainedSeconds = Double(next()) ?? 300.0
            case "--max-new-tokens": o.maxNewTokens = Int(next()) ?? 0
            case "--max-seq": o.maxSeq = Int(next()) ?? 2048
            case "--quant-format": o.quantFormat = next()
            case "--commit": o.commit = next()
            case "--device-label": o.deviceLabel = next()
            case "--energy-total-j": o.energyTotalJ = Double(next())
            case "--energy-json": o.energyJSON = next()
            case "--warm-steps": o.warmSteps = Int(next()) ?? 20
            case "--out": o.outPath = next()
            default: break
            }
            i += 1
        }
        return o
    }
}

struct MeasurementError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

func uptimeSeconds() -> Double {
    Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000_000.0
}

func architecture() -> String {
    var info = utsname()
    uname(&info)
    return withUnsafePointer(to: &info.machine) {
        $0.withMemoryRebound(to: CChar.self, capacity: Int(_SYS_NAMELEN)) {
            String(cString: $0)
        }
    }
}

func physicalFootprintBytes() -> UInt64? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? info.phys_footprint : nil
}

func nearestRankPercentile(_ values: [Double], _ q: Double) -> Double? {
    if values.isEmpty { return nil }
    let sorted = values.sorted()
    let idx = max(0, min(sorted.count - 1, Int(ceil(q * Double(sorted.count))) - 1))
    return sorted[idx]
}

func resolvePath(_ path: String) -> String {
    if path.hasPrefix("/") { return path }
    if let res = Bundle.main.resourcePath {
        let candidate = (res as NSString).appendingPathComponent(path)
        if FileManager.default.fileExists(atPath: candidate) {
            return candidate
        }
    }
    return path
}

func loadPromptIds(_ path: String) throws -> [Int32] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    guard let raw = try JSONSerialization.jsonObject(with: data) as? [Any] else {
        throw MeasurementError("prompt ids file must be a JSON array of integers")
    }
    var ids: [Int32] = []
    for v in raw {
        guard let n = v as? NSNumber else {
            throw MeasurementError("prompt id is not an integer")
        }
        ids.append(n.int32Value)
    }
    if ids.isEmpty {
        throw MeasurementError("prompt ids file is empty")
    }
    return ids
}

func makeInt32Array(_ values: [Int32]) throws -> MLMultiArray {
    let shape: [NSNumber] = [1, NSNumber(value: values.count)]
    let arr = try MLMultiArray(shape: shape, dataType: .int32)
    for (i, v) in values.enumerated() {
        arr[[NSNumber(value: 0), NSNumber(value: i)]] = NSNumber(value: v)
    }
    return arr
}

func zerosLikeConstraint(_ description: MLFeatureDescription) throws -> MLMultiArray {
    guard let constraint = description.multiArrayConstraint else {
        throw MeasurementError("input \(description.name) is not an MLMultiArray")
    }
    let shape = constraint.shape
    let arr = try MLMultiArray(shape: shape, dataType: constraint.dataType)
    let count = arr.count
    let ptr = arr.dataPointer
    if constraint.dataType == .float16 {
        // zero-filled memory is 0.0 for float16/float32/int32
        memset(ptr, 0, count * MemoryLayout<UInt16>.size)
    } else if constraint.dataType == .double {
        memset(ptr, 0, count * MemoryLayout<Double>.size)
    } else if constraint.dataType == .float32 {
        memset(ptr, 0, count * MemoryLayout<Float>.size)
    } else if constraint.dataType == .int32 {
        memset(ptr, 0, count * MemoryLayout<Int32>.size)
    } else {
        memset(ptr, 0, count * MemoryLayout<UInt8>.size)
    }
    return arr
}

func greedyArgmax(_ logits: MLMultiArray) throws -> Int32 {
    let shape = logits.shape.map { $0.intValue }
    guard let vocab = shape.last, vocab > 0 else {
        throw MeasurementError("logits has empty last dimension")
    }
    let outer = shape.dropLast().reduce(1) { $0 * $1 }
    let offset = (outer - 1) * vocab
    var bestIdx = 0
    var bestVal = -Float.greatestFiniteMagnitude
    for v in 0..<vocab {
        let idx = offset + v
        let value = logits[idx].floatValue
        if value > bestVal {
            bestVal = value
            bestIdx = v
        }
    }
    return Int32(bestIdx)
}

func runBenchmark(_ opts: Options) throws -> [String: Any] {
    if opts.modelPath.isEmpty {
        throw MeasurementError("--model <path .mlpackage|.mlmodelc> is required")
    }
    if opts.promptIdsFile.isEmpty {
        throw MeasurementError("--prompt-ids-file <json array> is required")
    }
    if !["cold", "warm", "sustained"].contains(opts.mode) {
        throw MeasurementError("--mode must be cold, warm or sustained")
    }
    let processStart = opts.processStartUptime > 0 ? opts.processStartUptime : uptimeSeconds()
    let promptIds = try loadPromptIds(resolvePath(opts.promptIdsFile))

    let modelURL = URL(fileURLWithPath: resolvePath(opts.modelPath))
    var compiledURL = modelURL
    if modelURL.pathExtension == "mlpackage" {
        compiledURL = try MLModel.compileModel(at: modelURL)
    }
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine

    let loadStart = uptimeSeconds()
    let model = try MLModel(contentsOf: compiledURL, configuration: config)
    let loadDone = uptimeSeconds()

    let inputDescriptions = model.modelDescription.inputDescriptionsByName
    guard inputDescriptions["input_ids"] != nil else {
        throw MeasurementError("model contract violation: missing `input_ids` input")
    }
    let outputDescriptions = model.modelDescription.outputDescriptionsByName
    guard outputDescriptions["logits"] != nil else {
        throw MeasurementError("model contract violation: missing `logits` output")
    }
    let fixedInputLen: Int? = {
        guard let shape = inputDescriptions["input_ids"]?.multiArrayConstraint?.shape,
              let last = shape.last?.intValue, last > 0 else { return nil }
        return last
    }()
    func fitIds(_ values: [Int32], to len: Int?) -> [Int32] {
        guard let n = len, n > 0, values.count != n else { return values }
        if values.count > n { return Array(values.suffix(n)) }
        var out = values
        let pad = values.last ?? 0
        while out.count < n { out.append(pad) }
        return out
    }

    var carried: [String: MLMultiArray] = [:]
    for (name, desc) in inputDescriptions {
        if name == "input_ids" || name == "position_ids" { continue }
        carried[name] = try zerosLikeConstraint(desc)
    }
    let hasCarriedState = !carried.isEmpty
    func resetCarried() {
        for (name, desc) in inputDescriptions {
            if name == "input_ids" || name == "position_ids" { continue }
            if let fresh = try? zerosLikeConstraint(desc) {
                carried[name] = fresh
            }
        }
    }
    func carriedOutputNames(_ inputName: String) -> [String] {
        var names: [String] = []
        if inputName.hasPrefix("kv_in_") {
            names.append("kv_out_" + String(inputName.dropFirst("kv_in_".count)))
        } else if inputName.hasPrefix("in_") {
            names.append("out_" + String(inputName.dropFirst(3)))
        }
        if inputName.hasSuffix("_in") {
            names.append(String(inputName.dropLast(3)) + "_out")
        }
        if !names.contains(inputName) {
            names.append(inputName)
        }
        return names
    }

    let peakLock = NSLock()
    var peakBytes: UInt64 = physicalFootprintBytes() ?? 0
    var peakSamplerStop = false
    let samplerQueue = DispatchQueue(label: "npu.bench.memory")
    samplerQueue.async {
        while true {
            peakLock.lock()
            let stop = peakSamplerStop
            peakLock.unlock()
            if stop { break }
            if let b = physicalFootprintBytes() {
                peakLock.lock()
                if b > peakBytes { peakBytes = b }
                peakLock.unlock()
            }
            usleep(10_000)
        }
    }

    func step(_ tokens: [Int32], positionOffset: Int) throws -> Int32 {
        var features: [String: MLFeatureValue] = [:]
        let ids = fitIds(tokens, to: fixedInputLen)
        features["input_ids"] = MLFeatureValue(multiArray: try makeInt32Array(ids))
        if inputDescriptions["position_ids"] != nil {
            let positions = (positionOffset..<(positionOffset + tokens.count)).map { Int32($0) }
            features["position_ids"] = MLFeatureValue(multiArray: try makeInt32Array(fitIds(positions, to: fixedInputLen)))
        }
        for (name, arr) in carried {
            features[name] = MLFeatureValue(multiArray: arr)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: features)
        let out = try model.prediction(from: provider)
        guard let logits = out.featureValue(for: "logits")?.multiArrayValue else {
            throw MeasurementError("prediction returned no `logits` MLMultiArray")
        }
        for (name, _) in inputDescriptions {
            if name == "input_ids" || name == "position_ids" { continue }
            let candidates = carriedOutputNames(name)
            for cand in candidates {
                if let next = out.featureValue(for: cand)?.multiArrayValue {
                    carried[name] = next
                    break
                }
            }
        }
        return try greedyArgmax(logits)
    }

    // Warmup / cold first token
    let gen = Array(promptIds.prefix(opts.maxSeq))
    var warmupRuns = 0
    if opts.mode != "cold" {
        resetCarried()
        _ = try step(gen, positionOffset: 0)
        warmupRuns = 1
        resetCarried()
    }
    let firstStart = uptimeSeconds()
    let firstToken = try step(gen, positionOffset: 0)
    let firstTokenAt = uptimeSeconds()

    var tokens = gen
    tokens.append(firstToken)
    var itlSamplesMs: [Double] = []
    var generated = 1
    var prev = firstTokenAt
    let windowStart = firstTokenAt
    var resets = 0

    func decodeInput(_ currentTokens: [Int32], forcePrefill: Bool) -> ([Int32], Int) {
        if hasCarriedState && !forcePrefill {
            return ([currentTokens[currentTokens.count - 1]], currentTokens.count - 1)
        }
        return (currentTokens, 0)
    }

    if opts.mode == "warm" {
        var forcePrefill = false
        for _ in 0..<max(0, opts.warmSteps - 1) {
            if tokens.count >= opts.maxSeq {
                tokens = gen
                resetCarried()
                resets += 1
                forcePrefill = true
            }
            let (inputTokens, posOffset) = decodeInput(tokens, forcePrefill: forcePrefill)
            forcePrefill = false
            let t = try step(inputTokens, positionOffset: posOffset)
            tokens.append(t)
            generated += 1
            let now = uptimeSeconds()
            itlSamplesMs.append((now - prev) * 1000.0)
            prev = now
        }
    } else if opts.mode == "sustained" {
        var forcePrefill = false
        while true {
            let now = uptimeSeconds()
            if now - windowStart >= opts.sustainedSeconds { break }
            if opts.maxNewTokens > 0 && generated - 1 >= opts.maxNewTokens { break }
            if tokens.count >= opts.maxSeq {
                tokens = gen
                resetCarried()
                resets += 1
                forcePrefill = true
            }
            let (inputTokens, posOffset) = decodeInput(tokens, forcePrefill: forcePrefill)
            forcePrefill = false
            let t = try step(inputTokens, positionOffset: posOffset)
            tokens.append(t)
            generated += 1
            let done = uptimeSeconds()
            itlSamplesMs.append((done - prev) * 1000.0)
            prev = done
        }
    }
    let end = uptimeSeconds()

    peakLock.lock()
    peakSamplerStop = true
    peakLock.unlock()
    if let b = physicalFootprintBytes() {
        peakLock.lock()
        if b > peakBytes { peakBytes = b }
        peakLock.unlock()
    }

    var energyTotalJ: Double? = opts.energyTotalJ
    if energyTotalJ == nil && !opts.energyJSON.isEmpty {
        if let data = FileManager.default.contents(atPath: resolvePath(opts.energyJSON)),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let e = obj["total_energy_j"] as? NSNumber {
            energyTotalJ = e.doubleValue
        }
    }
    let decodeTokens = max(1, generated)
    let energyPerToken = energyTotalJ.map { $0 / Double(decodeTokens) }
    func jsonNumber(_ value: Double?) -> Any {
        if let v = value { return v }
        return NSNull()
    }

    let os = ProcessInfo.processInfo.operatingSystemVersion
    let result: [String: Any] = [
        "schema_version": 1,
        "bounty": 48,
        "device": opts.deviceLabel,
        "backend": "coreml",
        "compute_units": "cpuAndNeuralEngine",
        "architecture": architecture(),
        "os_version": "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)",
        "quantization_format": opts.quantFormat,
        "commit": opts.commit,
        "mode": opts.mode,
        "model_path": opts.modelPath,
        "fixed_input_tokens": fixedInputLen.map { $0 as Any } ?? NSNull(),
        "prompt_tokens": gen.count,
        "generated_tokens": generated,
        "warmup_steps": warmupRuns,
        "decode_input_mode": hasCarriedState ? "incremental_carried_state" : "full_sequence",
        "context_resets": resets,
        "load_ms": (loadDone - loadStart) * 1000.0,
        "cold_load_ms": (firstTokenAt - processStart) * 1000.0,
        "warm_ttft_ms": (firstTokenAt - firstStart) * 1000.0,
        "total_wall_ms": (end - processStart) * 1000.0,
        "decode_window_s": end - windowStart,
        "itl_samples_ms": itlSamplesMs,
        "itl_p50_ms": jsonNumber(nearestRankPercentile(itlSamplesMs, 0.50)),
        "itl_p95_ms": jsonNumber(nearestRankPercentile(itlSamplesMs, 0.95)),
        "peak_memory_bytes": NSNumber(value: peakBytes),
        "energy_total_j": jsonNumber(energyTotalJ),
        "energy_per_token_j": jsonNumber(energyPerToken),
        "energy_status": energyPerToken == nil ? "EXTERNAL_INSTRUMENT_REQUIRED" : "MEASURED",
        "output_token_ids": tokens.suffix(min(tokens.count, 64)).map { Int($0) },
        "output_first_token_id": Int(firstToken),
    ]
    return result
}

#if NPU_BENCH_CLI
@main
struct NpuBenchMain {
    static func main() {
        var opts = Options.parse(Array(CommandLine.arguments.dropFirst()))
        opts.processStartUptime = uptimeSeconds()
        do {
            let result = try runBenchmark(opts)
            let data = try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys])
            if let text = String(data: data, encoding: .utf8) {
                if !opts.outPath.isEmpty {
                    try text.write(toFile: opts.outPath, atomically: true, encoding: .utf8)
                }
                print(text)
            }
        } catch {
            let err: [String: Any] = [
                "status": "FAILED",
                "error": String(describing: error),
                "code": 1,
            ]
            if let data = try? JSONSerialization.data(withJSONObject: err, options: [.prettyPrinted, .sortedKeys]),
               let text = String(data: data, encoding: .utf8) {
                FileHandle.standardError.write((text + "\n").data(using: .utf8)!)
            }
            exit(1)
        }
    }
}
#endif
