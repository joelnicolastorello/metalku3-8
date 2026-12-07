import Foundation
import Testing
@testable import QwenFieldfareCore

@Suite struct Qwen4NGramHasherTests {
    static let eos: Int64 = 248_044

    static let expectedRows: [(token: Int64, rows: [Int64])] = [
        (9707, [16_410_909, 19_682_426, 15_103_253, 931_661, 7_006_798, 16_506_014, 11_511_789, 12_932_600,
                9_641_062, 2_022_025, 9_276_885, 17_890_368, 16_840_727, 17_006_314, 10_664_840, 983_001]),
        (11, [18_158_303, 16_390_026, 5_652_286, 10_783_465, 18_191_048, 14_024_792, 7_804_688, 19_565_949,
                15_132_093, 12_583_145, 17_918_928, 17_198_399, 19_336_005, 1_798_412, 9_358_199, 7_698_412]),
        (1879, [6_380_558, 6_411_569, 16_460_646, 18_566_924, 14_692_902, 6_742_031, 4_822_464, 8_942_259,
                4_226_576, 10_352_118, 10_933_134, 18_908_296, 2_181_202, 5_474_283, 19_909_868, 12_120_529]),
        (eos, [18_827_606, 7_700_909, 16_521_492, 5_780_244, 1_132_716, 518_772, 474_636, 2_052_444,
                3_793_042, 4_135_495, 19_854_118, 7_756_007, 8_974_381, 11_244_867, 5_568_778, 18_942_175]),
        (42, [4_064_167, 1_428_203, 3_851_701, 3_435_037, 9_826_178, 6_088_052, 1_229_153, 16_147_506,
                15_176_333, 8_463_026, 16_828_261, 8_932_697, 8_447_425, 9_188_001, 3_040_550, 14_346_697]),
        (7, [5_399_879, 15_172_532, 10_059_607, 2_902_352, 16_768_401, 14_723_895, 11_657_286, 7_568_754,
                916_417, 8_457_198, 15_739_999, 10_196_386, 7_743_724, 5_650_774, 5_033_060, 2_544_010]),
    ]

    @Test func headVocabularySizesMatchCheckpointTables() throws {
        let hasher = Qwen4NGramHasher(configuration: try Qwen4Fixtures.configuration().text, pleLayerIndex: 0)
        #expect(hasher.headVocabSizes == [
            20_000_003, 20_000_023, 20_000_033, 20_000_047, 20_000_059, 20_000_063, 20_000_069, 20_000_077,
            20_000_081, 20_000_093, 20_000_107, 20_000_147, 20_000_153, 20_000_159, 20_000_161, 20_000_171,
        ])
    }

    @Test func multipliersMatchReference() throws {
        let hasher = Qwen4NGramHasher(configuration: try Qwen4Fixtures.configuration().text, pleLayerIndex: 0)
        #expect(hasher.multipliers == [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071])
    }

    @Test func rowsMatchReferenceAcrossEndOfSequence() throws {
        let hasher = Qwen4NGramHasher(configuration: try Qwen4Fixtures.configuration().text, pleLayerIndex: 0)
        var history = hasher.makeHistory()
        for expected in Self.expectedRows {
            #expect(hasher.rows(for: expected.token, history: history) == expected.rows)
            history.advance(with: expected.token)
        }
    }

    @Test func rowsStayInsideEachHeadTable() throws {
        let hasher = Qwen4NGramHasher(configuration: try Qwen4Fixtures.configuration().text, pleLayerIndex: 0)
        var history = hasher.makeHistory()
        for token in [0, 1, 248_319, 151_643, 248_044] as [Int64] {
            let rows = hasher.rows(for: token, history: history)
            for (row, size) in zip(rows, hasher.headVocabSizes) {
                #expect(row >= 0 && row < size)
            }
            history.advance(with: token)
        }
    }

    @Test func floorModuloMatchesPythonForNegativeValues() {
        #expect(Qwen4NGramHasher.floorModulo(-7, 5) == 3)
        #expect(Qwen4NGramHasher.floorModulo(7, 5) == 2)
    }
}
