import Foundation
import Testing
@testable import QwenFieldfareCore

@Suite struct Qwen4NGramHasherTests {
    static let eos: Int64 = 248_044

    static let expectedRows: [(token: Int64, rows: [Int64])] = [
        (9707, [3_759_915, 772_435, 1_318_557, 4_880_714, 1_144_751, 2_748_304, 7_588_892, 2_350_152,
                7_530_101, 7_760_161, 7_614_208, 7_286_816, 7_744_610, 5_468_291, 6_915_160, 51_095]),
        (11, [320_016, 9_666_563, 5_340_727, 3_572_188, 3_068_653, 9_757_552, 5_040_548, 4_973_915,
              5_777_244, 2_763_872, 1_522_508, 3_708_304, 5_311_177, 8_064_173, 9_135_485, 4_531_536]),
        (1879, [1_493_539, 3_961_315, 9_850_425, 9_605_444, 9_650_371, 1_895_371, 3_702_710, 6_851_762,
                9_714_031, 8_275_954, 4_442_323, 3_324_646, 1_959_010, 452_215, 7_125_974, 6_107_048]),
        (eos, [2_027_728, 3_371_919, 5_747_263, 1_717_374, 5_563_352, 550_831, 9_474_464, 531_149,
               1_946_836, 292_865, 580_354, 5_759_382, 5_877_322, 6_545_206, 9_234_721, 9_086_554]),
        (42, [5_998_820, 4_601_780, 4_612_110, 7_332_935, 2_378_936, 490_518, 5_955_897, 4_891_163,
              9_618_182, 2_045_813, 8_748_122, 788_191, 4_469_009, 6_327_670, 1_798_829, 2_156_681]),
        (7, [7_503_332, 6_190_706, 1_685_976, 3_315_112, 4_950_800, 2_910_694, 4_358_117, 3_973_095,
             5_649_499, 6_954_304, 9_501_344, 6_561_138, 8_212_417, 6_373_320, 1_344_977, 5_855_697]),
    ]

    @Test func headVocabularySizesMatchCheckpointTables() throws {
        let hasher = Qwen4NGramHasher(configuration: try Qwen4Fixtures.configuration().text, pleLayerIndex: 0)
        #expect(hasher.headVocabSizes == [
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
            10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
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
