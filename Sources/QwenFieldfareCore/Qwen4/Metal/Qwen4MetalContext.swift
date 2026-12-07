import Foundation
import Metal

public enum Qwen4MetalError: Error, LocalizedError, Equatable {
    case unavailable(String)
    case missingShader(String)
    case compileFailed(String)
    case timedOut(String)

    public var errorDescription: String? {
        switch self {
        case .unavailable(let what):
            return "Metal 4 could not create \(what)."
        case .missingShader(let name):
            return "The shader source \(name) is missing from the bundle."
        case .compileFailed(let detail):
            return "Metal 4 shader compilation failed: \(detail)"
        case .timedOut(let what):
            return "The GPU did not finish \(what) in time."
        }
    }
}

public final class Qwen4MetalContext {
    static let shaderModules = ["qwen4_hyper", "qwen4_router", "qwen4_moe", "qwen4_deltanet", "qwen4_attention", "qwen4_ple"]

    public let device: any MTLDevice
    public let queue: any MTL4CommandQueue
    public let residency: any MTLResidencySet
    let library: any MTLLibrary
    let compiler: any MTL4Compiler

    public init() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw Qwen4MetalError.unavailable("a device")
        }
        guard let queue = device.makeMTL4CommandQueue() else {
            throw Qwen4MetalError.unavailable("a command queue")
        }
        let compiler: any MTL4Compiler
        do {
            compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
        } catch {
            throw Qwen4MetalError.unavailable("a compiler: \(error)")
        }
        let residencyDescriptor = MTLResidencySetDescriptor()
        residencyDescriptor.label = "qwen4.resident"
        let residency: any MTLResidencySet
        do {
            residency = try device.makeResidencySet(descriptor: residencyDescriptor)
        } catch {
            throw Qwen4MetalError.unavailable("a residency set: \(error)")
        }
        queue.addResidencySet(residency)
        self.device = device
        self.queue = queue
        self.compiler = compiler
        self.residency = residency
        self.library = try Self.compileLibrary(compiler: compiler)
    }

    static func compileLibrary(compiler: any MTL4Compiler) throws -> any MTLLibrary {
        var source = ""
        for module in shaderModules {
            let url = Bundle.module.url(forResource: module, withExtension: "metal", subdirectory: "Metal/Qwen4")
            guard let url, let text = try? String(contentsOf: url, encoding: .utf8) else {
                throw Qwen4MetalError.missingShader(module)
            }
            source += text + "\n"
        }
        let descriptor = MTL4LibraryDescriptor()
        descriptor.source = source
        descriptor.name = "qwen4"
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        options.mathMode = .fast
        descriptor.options = options
        do {
            return try compiler.makeLibrary(descriptor: descriptor)
        } catch {
            throw Qwen4MetalError.compileFailed(String(describing: error))
        }
    }

    public func pipeline(_ name: String) throws -> any MTLComputePipelineState {
        let function = MTL4LibraryFunctionDescriptor()
        function.name = name
        function.library = library
        let descriptor = MTL4ComputePipelineDescriptor()
        descriptor.computeFunctionDescriptor = function
        descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth = true
        do {
            return try compiler.makeComputePipelineState(descriptor: descriptor)
        } catch {
            throw Qwen4MetalError.compileFailed("\(name): \(error)")
        }
    }

    public func makeResidentBuffer(length: Int, label: String) throws -> any MTLBuffer {
        guard let buffer = device.makeBuffer(length: max(length, 16), options: .storageModeShared) else {
            throw Qwen4MetalError.unavailable("a buffer of \(length) bytes")
        }
        buffer.label = label
        residency.addAllocation(buffer)
        return buffer
    }

    public func makeArgumentTable(bindings: Int) throws -> any MTL4ArgumentTable {
        let descriptor = MTL4ArgumentTableDescriptor()
        descriptor.maxBufferBindCount = bindings
        do {
            return try device.makeArgumentTable(descriptor: descriptor)
        } catch {
            throw Qwen4MetalError.unavailable("an argument table: \(error)")
        }
    }

    public func commitResidency() {
        residency.commit()
    }
}
