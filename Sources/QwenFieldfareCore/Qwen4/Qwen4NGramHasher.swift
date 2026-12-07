import Foundation

public struct Qwen4NGramHistory: Equatable, Sendable {
    public private(set) var tokens: [Int64]

    public init(length: Int, eosTokenId: Int64) {
        tokens = Array(repeating: eosTokenId, count: length)
    }

    public mutating func advance(with token: Int64) {
        guard !tokens.isEmpty else { return }
        tokens.removeFirst()
        tokens.append(token)
    }
}

public struct Qwen4NGramHasher: Equatable, Sendable {
    static let splitmixGamma: UInt64 = 0x9E37_79B9_7F4A_7C15
    static let splitmixFirstMultiplier: UInt64 = 0xBF58_476D_1CE4_E5B9
    static let splitmixSecondMultiplier: UInt64 = 0x94D0_49BB_1331_11EB
    static let layerSeedPrime = 10_007

    public let ngramSize: Int
    public let headsPerNgram: Int
    public let eosTokenId: Int64
    public let headVocabSizes: [Int64]
    public let multipliers: [Int64]

    public init(configuration: Qwen4TextConfiguration, pleLayerIndex: Int) {
        ngramSize = configuration.ngramSize
        headsPerNgram = configuration.headsPerNgram
        eosTokenId = Int64(configuration.eosTokenId)
        let heads = configuration.ngramHeads
        let firstGlobalHead = pleLayerIndex * heads
        let primes = Self.primesAfter(configuration.ngramVocabSizeBase - 1, count: firstGlobalHead + heads)
        headVocabSizes = primes.suffix(heads).map { Int64($0) }
        multipliers = Self.multipliers(
            vocabSize: configuration.vocabSize,
            ngramSize: configuration.ngramSize,
            seed: configuration.seed + Self.layerSeedPrime * pleLayerIndex)
    }

    public func makeHistory() -> Qwen4NGramHistory {
        Qwen4NGramHistory(length: ngramSize - 1, eosTokenId: eosTokenId)
    }

    public func rows(for token: Int64, history: Qwen4NGramHistory) -> [Int64] {
        let context = ngramTokens(for: token, history: history)
        var mixed = context[0] &* multipliers[0]
        var rows: [Int64] = []
        rows.reserveCapacity(headVocabSizes.count)
        for step in 1..<ngramSize {
            mixed ^= context[step] &* multipliers[step]
            let firstHead = (step - 1) * headsPerNgram
            for head in firstHead..<(firstHead + headsPerNgram) {
                rows.append(Self.floorModulo(mixed, headVocabSizes[head]))
            }
        }
        return rows
    }

    private func ngramTokens(for token: Int64, history: Qwen4NGramHistory) -> [Int64] {
        let past = history.tokens
        var context: [Int64] = [token]
        for step in 1..<ngramSize {
            let older = past[past.count - step]
            let previous = context[step - 1]
            context.append(step >= 2 && previous == eosTokenId ? eosTokenId : older)
        }
        return context
    }

    static func floorModulo(_ value: Int64, _ divisor: Int64) -> Int64 {
        let remainder = value % divisor
        return remainder < 0 ? remainder + divisor : remainder
    }

    static func splitmix64(_ input: UInt64) -> UInt64 {
        var value = input &+ splitmixGamma
        value = (value ^ (value >> 30)) &* splitmixFirstMultiplier
        value = (value ^ (value >> 27)) &* splitmixSecondMultiplier
        return value ^ (value >> 31)
    }

    static func multipliers(vocabSize: Int, ngramSize: Int, seed: Int) -> [Int64] {
        let halfBound = UInt64(max(1, Int64.max / Int64(max(vocabSize, 1)) / 2))
        return (0..<ngramSize).map { index in
            let mixedSeed = UInt64(seed) &+ splitmixGamma &* UInt64(index + 1)
            return Int64(2 * (splitmix64(mixedSeed) % halfBound) + 1)
        }
    }

    static func primesAfter(_ start: Int, count: Int) -> [Int] {
        var primes: [Int] = []
        primes.reserveCapacity(count)
        var candidate = start
        while primes.count < count {
            candidate += 1
            if isPrime(candidate) {
                primes.append(candidate)
            }
        }
        return primes
    }

    static func isPrime(_ value: Int) -> Bool {
        if value < 2 {
            return false
        }
        if value % 2 == 0 {
            return value == 2
        }
        var divisor = 3
        while divisor * divisor <= value {
            if value % divisor == 0 {
                return false
            }
            divisor += 2
        }
        return true
    }
}
