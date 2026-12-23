#include "placer3d/detailed_placer.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/fft2d.hpp"
#include "placer3d/global_placer.hpp"
#include "placer3d/parser.hpp"
#include "placer3d/small_solver.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <random>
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

static void testElectrostaticField2D() {
    // Test exact Poisson solution on single cosine mode:
    // rho(x, y) = cos(pi*u*x/W) * cos(pi*v*y/H)
    // Exact phi(x, y) = rho(x, y) / (wu^2 + wv^2)
    // Exact Ex(x, y) = +wu * sin(pi*u*x/W) * cos(pi*v*y/H) / (wu^2 + wv^2)
    // Exact Ey(x, y) = +wv * cos(pi*u*x/W) * sin(pi*v*y/H) / (wu^2 + wv^2)
    constexpr double kPi = 3.141592653589793238462643383279502884;
    const int nx = 32, ny = 16;
    const double W = 1.25, H = 0.8;
    const int u = 3, v = 2;
    const double wu = kPi * u / W;
    const double wv = kPi * v / H;
    const double denom = wu * wu + wv * wv;

    std::vector<double> rho(nx * ny);
    for (int k = 0; k < ny; ++k) {
        const double y = (k + 0.5) * H / ny;
        for (int j = 0; j < nx; ++j) {
            const double x = (j + 0.5) * W / nx;
            rho[k * nx + j] = std::cos(wu * x) * std::cos(wv * y);
        }
    }

    ElectrostaticField2D field(nx, ny, W, H);
    std::vector<double> ex, ey, phi;
    field.solve(rho, ex, ey, &phi);

    double max_err_phi = 0.0, max_err_ex = 0.0, max_err_ey = 0.0;
    for (int k = 0; k < ny; ++k) {
        const double y = (k + 0.5) * H / ny;
        for (int j = 0; j < nx; ++j) {
            const double x = (j + 0.5) * W / nx;
            const double ref_phi = std::cos(wu * x) * std::cos(wv * y) / denom;
            const double ref_ex  = wu * std::sin(wu * x) * std::cos(wv * y) / denom;
            const double ref_ey  = wv * std::cos(wu * x) * std::sin(wv * y) / denom;
            max_err_phi = std::max(max_err_phi, std::abs(phi[k * nx + j] - ref_phi));
            max_err_ex  = std::max(max_err_ex,  std::abs(ex[k * nx + j]  - ref_ex));
            max_err_ey  = std::max(max_err_ey,  std::abs(ey[k * nx + j]  - ref_ey));
        }
    }
    CHECK(max_err_phi < 1e-12);
    CHECK(max_err_ex  < 1e-12);
    CHECK(max_err_ey  < 1e-12);

    // Also test repulsion sign: positive peak at center -> Ex > 0 to the right, Ex < 0 to the left
    std::fill(rho.begin(), rho.end(), 0.0);
    rho[(ny / 2) * nx + (nx / 2)] = 10.0;
    field.solve(rho, ex, ey, &phi);
    CHECK(ex[(ny / 2) * nx + (nx / 2 + 2)] > 0.0);
    CHECK(ex[(ny / 2) * nx + (nx / 2 - 2)] < 0.0);
    CHECK(ey[(ny / 2 + 2) * nx + (nx / 2)] > 0.0);
    CHECK(ey[(ny / 2 - 2) * nx + (nx / 2)] < 0.0);
    CHECK(phi[(ny / 2) * nx + (nx / 2)] > phi[0]);

    std::cout << "[PASS] testElectrostaticField2D (max_err=" << max_err_ex << ")\n";
}

static void testGlobalPlacerCase2Smoke() {
    Design d = parseDesign("../testcase/public/Problem B_case2_0516.txt");
    GlobalPlacerParams p;
    p.max_iters_stage1 = 150;
    p.verbose = false;
    auto st = runStage1True3D(d, p);
    CHECK(static_cast<int32_t>(st.x.size()) == d.numInsts());
    for (int32_t i = 0; i < d.numInsts(); ++i) {
        CHECK(std::isfinite(st.x[i]) && std::isfinite(st.y[i]) && std::isfinite(st.z[i]));
        CHECK(st.z[i] >= -1e-9 && st.z[i] <= 1.0 + 1e-9);
    }
    std::cout << "[PASS] testGlobalPlacerCase2Smoke\n";
}

static void testSmallSolverAndSingleRow() {
    Design d = parseDesign("../testcase/public/Problem B_case1_0506.txt");
    Placement pl = solveSmallDesign(d, 42, false);
    EvalResult ev = evaluate(d, pl);
    CHECK(ev.legal);
    CHECK(ev.total_hpwl <= 100);  // Must match or beat Beta Rank #1 (100)

    HPWL before = ev.total_hpwl;
    optimizeSingleRowPositions(d, Die::Top, pl);
    optimizeSingleRowPositions(d, Die::Bottom, pl);
    EvalResult ev2 = evaluate(d, pl);
    CHECK(ev2.legal);
    CHECK(ev2.total_hpwl <= before);
    std::cout << "[PASS] testSmallSolverAndSingleRow (case1 HPWL=" << ev2.total_hpwl << ")\n";
}

int main() {
    omp_set_num_threads(8);
    testParseAndEvalCase1();
    testParseCase4Speed();
    testElectrostaticField2D();
    testGlobalPlacerCase2Smoke();
    testSmallSolverAndSingleRow();
    std::cout << "All unit tests passed!\n";
    return 0;
}
