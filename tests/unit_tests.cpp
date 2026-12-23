#include "placer3d/evaluator.hpp"
#include "placer3d/parser.hpp"

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "       \
                      << #cond << "\n";                                                  \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

using namespace placer3d;

static void testParseAndEvalCase1() {
    Design d = parseDesign("../testcase/public/Problem B_case1_0506.txt");
    CHECK(d.numInsts() == 8);
    CHECK(d.numNets() == 6);
    CHECK(d.dieW() == 30 && d.dieH() == 30);
    CHECK(d.max_util[dieIdx(Die::Top)] == 80);
    CHECK(d.max_util[dieIdx(Die::Bottom)] == 90);
    CHECK(d.termMinX() == 8 && d.termMaxX() == 22);
    CHECK(d.termPitchX() == 11 && d.termPitchY() == 11);

    // Same valid placement we tested against official evaluator (expected HPWL = 193)
    Placement pl;
    pl.init(d);
    // C1,C2,C3,C7 on Top; C4,C5,C6,C8 on Bottom
    pl.inst_die[0] = Die::Top;    pl.inst_x[0] = 0;  pl.inst_y[0] = 0;
    pl.inst_die[1] = Die::Top;    pl.inst_x[1] = 7;  pl.inst_y[1] = 0;
    pl.inst_die[2] = Die::Top;    pl.inst_x[2] = 0;  pl.inst_y[2] = 10;
    pl.inst_die[6] = Die::Top;    pl.inst_x[6] = 0;  pl.inst_y[6] = 20;

    pl.inst_die[3] = Die::Bottom; pl.inst_x[3] = 0;  pl.inst_y[3] = 0;
    pl.inst_die[4] = Die::Bottom; pl.inst_x[4] = 12; pl.inst_y[4] = 0;
    pl.inst_die[5] = Die::Bottom; pl.inst_x[5] = 0;  pl.inst_y[5] = 15;
    pl.inst_die[7] = Die::Bottom; pl.inst_x[7] = 16; pl.inst_y[7] = 15;

    int32_t cross = pl.updateCrossingFlags(d);
    CHECK(cross == 2);
    CHECK(pl.net_has_term[2] == 1 && pl.net_has_term[3] == 1);  // N3, N4
    pl.term_x[2] = 8;  pl.term_y[2] = 8;
    pl.term_x[3] = 19; pl.term_y[3] = 8;

    EvalResult res = evaluate(d, pl);
    CHECK(res.legal);
    CHECK(res.total_hpwl == 193);
    CHECK(computeHPWL(d, pl) == 193);

    // Check round-trip write & parse
    writePlacement(d, pl, "/tmp/test_placer3d_rt.out");
    Placement pl2 = parsePlacement(d, "/tmp/test_placer3d_rt.out");
    EvalResult res2 = evaluate(d, pl2);
    CHECK(res2.legal && res2.total_hpwl == 193);
    std::remove("/tmp/test_placer3d_rt.out");

    // Check terminal spacing violation detection
    pl.term_x[3] = 18;
    EvalResult res_bad = evaluate(d, pl);
    CHECK(!res_bad.legal);

    // Check diagonal terminal spacing is legal (HPWL = 185 from official evaluator)
    pl.term_x[3] = 19;
    pl.term_y[3] = 12;
    EvalResult res_diag = evaluate(d, pl);
    CHECK(res_diag.legal && res_diag.total_hpwl == 185);

    std::cout << "[PASS] testParseAndEvalCase1\n";
}

static void testParseCase4Speed() {
    Design d = parseDesign("../testcase/public/Problem B_case4_0524.txt");
    CHECK(d.numInsts() == 220845);
    CHECK(d.numNets() == 220071);
    std::cout << "[PASS] testParseCase4Speed (220,845 insts, 220,071 nets)\n";
}

int main() {
    testParseAndEvalCase1();
    testParseCase4Speed();
    std::cout << "All unit tests passed!\n";
    return 0;
}
