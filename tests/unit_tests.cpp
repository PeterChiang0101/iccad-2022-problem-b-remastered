#include "placer3d/detailed_placer.hpp"
#include "placer3d/evaluator.hpp"
#include "placer3d/fft2d.hpp"
#include "placer3d/fft3d.hpp"
#include "placer3d/global_placer.hpp"
#include "placer3d/legalizer.hpp"
#include "placer3d/parser.hpp"
#include "placer3d/partitioner.hpp"
#include "placer3d/small_solver.hpp"
#include "placer3d/strategy.hpp"
#include "placer3d/terminal_placer.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <vector>

#ifndef PLACER3D_SOURCE_DIR
#define PLACER3D_SOURCE_DIR "."
#endif

#ifndef PLACER3D_BINARY_PATH
#define PLACER3D_BINARY_PATH "./placer3d"
#endif

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "       \
                      << #cond << "\n";                                                  \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CHECK_THROWS(expr, ExcType)                                                      \
    do {                                                                                 \
        bool threw = false;                                                              \
        try {                                                                            \
            expr;                                                                        \
        } catch (const ExcType&) {                                                       \
            threw = true;                                                                \
        }                                                                                \
        if (!threw) {                                                                    \
            std::cerr << "CHECK_THROWS FAILED at " << __FILE__ << ":" << __LINE__ << ": "\
                      << #expr << " did not throw " << #ExcType << "\n";                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

using namespace placer3d;

static std::string repoPath(const std::string& rel) {
    return std::string(PLACER3D_SOURCE_DIR) + "/" + rel;
}

static std::string writeTmpText(const std::string& name, const std::string& content) {
    std::string path = "/tmp/placer3d_ut_" + name;
    std::ofstream ofs(path);
    ofs << content;
    return path;
}

static bool filesByteEqual(const std::string& a, const std::string& b) {
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    if (!fa || !fb) return false;
    std::string sa((std::istreambuf_iterator<char>(fa)), std::istreambuf_iterator<char>());
    std::string sb((std::istreambuf_iterator<char>(fb)), std::istreambuf_iterator<char>());
    return sa == sb;
}

static void testParserValidation() {
    // Valid synthetic parses
    Design tiny = parseDesign(repoPath("benchmarks/synthetic/tiny_hetero_8.txt"));
    CHECK(tiny.numInsts() == 8);
    CHECK(tiny.numNets() == 7);

    Design s200 = parseDesign(repoPath("benchmarks/synthetic/synth_hetero_200.txt"));
    CHECK(s200.numInsts() == 200);
    CHECK(s200.numNets() == 220);

    // Negative NumInstances
    const std::string neg_inst =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 0 0 20 20\nTopDieMaxUtil 80\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech TA\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances -3\nNumNets 0\n";
    auto p1 = writeTmpText("neg_inst.txt", neg_inst);
    CHECK_THROWS(parseDesign(p1), std::runtime_error);
    std::remove(p1.c_str());

    // Missing TopDieTech
    const std::string bad_tech =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 0 0 20 20\nTopDieMaxUtil 80\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech MISSING\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances 0\nNumNets 0\n";
    auto p2 = writeTmpText("bad_tech.txt", bad_tech);
    CHECK_THROWS(parseDesign(p2), std::runtime_error);
    std::remove(p2.c_str());

    // Unknown LibCell
    const std::string bad_lib =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 0 0 20 20\nTopDieMaxUtil 80\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech TA\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances 1\nInst C1 NO_SUCH_CELL\nNumNets 0\n";
    auto p3 = writeTmpText("bad_lib.txt", bad_lib);
    CHECK_THROWS(parseDesign(p3), std::runtime_error);
    std::remove(p3.c_str());

    // Duplicate instance name
    const std::string dup_inst =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 0 0 20 20\nTopDieMaxUtil 80\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech TA\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances 2\nInst C1 MC1\nInst C1 MC1\nNumNets 0\n";
    auto p4 = writeTmpText("dup_inst.txt", dup_inst);
    CHECK_THROWS(parseDesign(p4), std::runtime_error);
    std::remove(p4.c_str());

    // Unknown instance & pin in net
    const std::string bad_net =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 0 0 20 20\nTopDieMaxUtil 80\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech TA\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances 1\nInst C1 MC1\nNumNets 1\nNet N1 1\nPin C99/P1\n";
    auto p5 = writeTmpText("bad_net.txt", bad_net);
    CHECK_THROWS(parseDesign(p5), std::runtime_error);
    std::remove(p5.c_str());

    // Invalid DieSize & MaxUtil
    const std::string bad_die =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 20 0 10 20\nTopDieMaxUtil 80\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech TA\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances 0\nNumNets 0\n";
    auto p6 = writeTmpText("bad_die.txt", bad_die);
    CHECK_THROWS(parseDesign(p6), std::runtime_error);
    std::remove(p6.c_str());

    const std::string bad_util =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 0 0 20 20\nTopDieMaxUtil 120\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech TA\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances 0\nNumNets 0\n";
    auto p7 = writeTmpText("bad_util.txt", bad_util);
    CHECK_THROWS(parseDesign(p7), std::runtime_error);
    std::remove(p7.c_str());

    std::cout << "[PASS] testParserValidation\n";
}

static void testEvaluatorEdgeCases() {
    // Zero-net design
    const std::string znet_txt =
        "NumTechnologies 1\nTech TA 1\nLibCell MC1 4 4 1\nPin P1 2 2\n"
        "DieSize 0 0 20 20\nTopDieMaxUtil 80\nBottomDieMaxUtil 80\n"
        "TopDieRows 0 0 20 4 5\nBottomDieRows 0 0 20 4 5\n"
        "TopDieTech TA\nBottomDieTech TA\nTerminalSize 2 2\nTerminalSpacing 2\n"
        "NumInstances 2\nInst C1 MC1\nInst C2 MC1\nNumNets 0\n";
    auto pz = writeTmpText("zero_net.txt", znet_txt);
    Design dz = parseDesign(pz);
    std::remove(pz.c_str());

    Placement pl;
    pl.init(dz);
    pl.inst_die[0] = Die::Top;    pl.inst_x[0] = 0; pl.inst_y[0] = 0;
    pl.inst_die[1] = Die::Bottom; pl.inst_x[1] = 0; pl.inst_y[1] = 0;
    EvalResult ev = evaluate(dz, pl);
    CHECK(ev.legal && ev.total_hpwl == 0 && ev.num_terms == 0);

    // Overlap rejection
    pl.inst_die[1] = Die::Top; pl.inst_x[1] = 2; pl.inst_y[1] = 0;
    CHECK(!evaluate(dz, pl).legal);

    // Row misalignment rejection
    pl.inst_x[1] = 8; pl.inst_y[1] = 1;
    CHECK(!evaluate(dz, pl).legal);

    // Out-of-bounds rejection
    pl.inst_x[1] = 18; pl.inst_y[1] = 0;
    CHECK(!evaluate(dz, pl).legal);

    // Terminal boundary & Chebyshev spacing checks on tiny_hetero_8
    Design d = parseDesign(repoPath("benchmarks/synthetic/tiny_hetero_8.txt"));
    Placement pt = solveSmallDesign(d, 7, false);
    EvalResult et = evaluate(d, pt);
    CHECK(et.legal);
    for (int32_t n = 0; n < d.numNets(); ++n) {
        if (pt.net_has_term[n]) {
            Placement bad = pt;
            bad.term_x[n] = d.termMinX() - 1;
            CHECK(!evaluate(d, bad).legal);
            Placement bad2 = pt;
            bad2.net_has_term[n] = 0;
            CHECK(!evaluate(d, bad2).legal);
            break;
        }
    }

    std::cout << "[PASS] testEvaluatorEdgeCases\n";
}

static void testElectrostaticField2D() {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    auto checkCosine = [&](int nx, int ny, double W, double H, int u, int v) {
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
        double err_phi = 0.0, err_ex = 0.0, err_ey = 0.0;
        for (int k = 0; k < ny; ++k) {
            const double y = (k + 0.5) * H / ny;
            for (int j = 0; j < nx; ++j) {
                const double x = (j + 0.5) * W / nx;
                err_phi = std::max(err_phi, std::abs(phi[k * nx + j] - std::cos(wu * x) * std::cos(wv * y) / denom));
                err_ex  = std::max(err_ex,  std::abs(ex[k * nx + j]  - wu * std::sin(wu * x) * std::cos(wv * y) / denom));
                err_ey  = std::max(err_ey,  std::abs(ey[k * nx + j]  - wv * std::cos(wu * x) * std::sin(wv * y) / denom));
            }
        }
        CHECK(err_phi < 1e-12 && err_ex < 1e-12 && err_ey < 1e-12);
    };

    checkCosine(32, 16, 1.25, 0.8, 3, 2);
    checkCosine(16, 32, 0.75, 1.4, 2, 5);

    // Random stability & zero-mean potential
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> u01(0.0, 2.0);
    const int nx = 32, ny = 32;
    std::vector<double> rho(nx * ny), ex, ey, phi;
    for (auto& v : rho) v = u01(rng);
    ElectrostaticField2D field(nx, ny, 1.0, 1.0);
    field.solve(rho, ex, ey, &phi);
    double sum_phi = 0.0;
    for (size_t i = 0; i < rho.size(); ++i) {
        CHECK(std::isfinite(ex[i]) && std::isfinite(ey[i]) && std::isfinite(phi[i]));
        sum_phi += phi[i];
    }
    CHECK(std::abs(sum_phi / rho.size()) < 1e-12);

    // Repulsion sign check
    std::fill(rho.begin(), rho.end(), 0.0);
    rho[(ny / 2) * nx + (nx / 2)] = 10.0;
    field.solve(rho, ex, ey, &phi);
    CHECK(ex[(ny / 2) * nx + (nx / 2 + 2)] > 0.0);
    CHECK(ex[(ny / 2) * nx + (nx / 2 - 2)] < 0.0);
    CHECK(ey[(ny / 2 + 2) * nx + (nx / 2)] > 0.0);
    CHECK(ey[(ny / 2 - 2) * nx + (nx / 2)] < 0.0);
    CHECK(phi[(ny / 2) * nx + (nx / 2)] > phi[0]);

    std::cout << "[PASS] testElectrostaticField2D\n";
}

static void testElectrostaticField3D() {
    constexpr double kPi = 3.141592653589793238462643383279502884;
    auto check3D = [&](int nx, int ny, int nz, double W, double H, double D, int u, int v, int w) {
        const double wu = kPi * u / W;
        const double wv = kPi * v / H;
        const double ww = kPi * w / D;
        const double denom = wu * wu + wv * wv + ww * ww;

        ElectrostaticField3D f(nx, ny, nz, W, H, D);
        const size_t total = static_cast<size_t>(nx) * ny * nz;
        std::vector<double> rho(total);
        for (int l = 0; l < nz; ++l) {
            const double z = (l + 0.5) * D / nz;
            for (int k = 0; k < ny; ++k) {
                const double y = (k + 0.5) * H / ny;
                for (int j = 0; j < nx; ++j) {
                    const double x = (j + 0.5) * W / nx;
                    rho[f.idx(j, k, l)] = std::cos(wu * x) * std::cos(wv * y) * std::cos(ww * z);
                }
            }
        }
        std::vector<double> ex, ey, ez, phi;
        f.solve(rho, ex, ey, ez, &phi);

        double max_ep = 0.0, max_ex = 0.0, max_ey = 0.0, max_ez = 0.0;
        for (int l = 0; l < nz; ++l) {
            const double z = (l + 0.5) * D / nz;
            for (int k = 0; k < ny; ++k) {
                const double y = (k + 0.5) * H / ny;
                for (int j = 0; j < nx; ++j) {
                    const double x = (j + 0.5) * W / nx;
                    const size_t i = f.idx(j, k, l);
                    const double rp = std::cos(wu * x) * std::cos(wv * y) * std::cos(ww * z) / denom;
                    const double rx = wu * std::sin(wu * x) * std::cos(wv * y) * std::cos(ww * z) / denom;
                    const double ry = wv * std::cos(wu * x) * std::sin(wv * y) * std::cos(ww * z) / denom;
                    const double rz = ww * std::cos(wu * x) * std::cos(wv * y) * std::sin(ww * z) / denom;
                    max_ep = std::max(max_ep, std::abs(phi[i] - rp));
                    max_ex = std::max(max_ex, std::abs(ex[i] - rx));
                    max_ey = std::max(max_ey, std::abs(ey[i] - ry));
                    max_ez = std::max(max_ez, std::abs(ez[i] - rz));
                }
            }
        }
        CHECK(max_ep < 1e-12 && max_ex < 1e-12 && max_ey < 1e-12 && max_ez < 1e-12);
    };

    check3D(16, 16, 8, 1.0, 0.9, 0.5, 2, 3, 1);
    check3D(32, 16, 8, 1.3, 0.7, 0.6, 4, 1, 2);

    // 3D smooth Gaussian charge repulsion sign check along X, Y, and Z
    // (avoids Nyquist Gibbs ringing of a single-voxel Dirac delta)
    const int nx = 16, ny = 16, nz = 8;
    ElectrostaticField3D f(nx, ny, nz, 1.0, 1.0, 0.5);
    std::vector<double> rho(nx * ny * nz, 0.0), ex, ey, ez, phi;
    for (int l = 0; l < nz; ++l) {
        const double dz = (l + 0.5) * 0.5 / nz - 0.25;
        for (int k = 0; k < ny; ++k) {
            const double dy = (k + 0.5) / ny - 0.5;
            for (int j = 0; j < nx; ++j) {
                const double dx = (j + 0.5) / nx - 0.5;
                rho[f.idx(j, k, l)] = std::exp(-20.0 * (dx * dx + dy * dy + dz * dz));
            }
        }
    }
    f.solve(rho, ex, ey, ez, &phi);
    CHECK(ex[f.idx(10, 8, 4)] > 0.0 && ex[f.idx(5, 8, 4)] < 0.0);
    CHECK(ey[f.idx(8, 10, 4)] > 0.0 && ey[f.idx(8, 5, 4)] < 0.0);
    CHECK(ez[f.idx(8, 8, 6)]  > 0.0 && ez[f.idx(8, 8, 1)] < 0.0);
    CHECK(phi[f.idx(8, 8, 4)] > phi[0]);

    std::cout << "[PASS] testElectrostaticField3D\n";
}

static void testBiHPWLAndFDAExactness() {
    // Include duplicate-pin intervals (min_dx != max_dx) and heterogeneous offsets!
    std::vector<UniqueNetInst> uinsts = {
        {0, -0.05, 0.04, -0.02, 0.03, -0.08, 0.06, -0.04, 0.05},
        {1, -0.01, 0.01, -0.02, 0.02, -0.03, 0.02, -0.04, 0.03},
        {2,  0.00, 0.02, -0.01, 0.03, -0.02, 0.04, -0.02, 0.05},
        {3, -0.04, 0.00, -0.03, 0.01, -0.06, 0.01, -0.05, 0.02},
        {4,  0.00, 0.00,  0.00, 0.00,  0.01, 0.01, -0.01, 0.01},
    };
    std::vector<double> cx = {0.20, 0.35, 0.55, 0.40, 0.28};
    std::vector<double> cy = {0.15, 0.30, 0.25, 0.50, 0.42};
    std::vector<uint8_t> delta = {1, 0, 1, 0, 1};
    const double z_max = 0.5;
    const double fda_w = 1.25;

    auto bruteBiHPWL = [&](const std::vector<uint8_t>& d, bool use_bi) -> double {
        constexpr double INF = 1e30;
        double tlx = INF, tux = -INF, tly = INF, tuy = -INF;
        double blx = INF, bux = -INF, bly = INF, buy = -INF;
        bool ht = false, hb = false;
        for (const auto& u : uinsts) {
            const int id = u.inst_id;
            if (d[id]) {
                ht = true;
                tlx = std::min(tlx, cx[id] + u.min_dxt); tux = std::max(tux, cx[id] + u.max_dxt);
                tly = std::min(tly, cy[id] + u.min_dyt); tuy = std::max(tuy, cy[id] + u.max_dyt);
            } else {
                hb = true;
                blx = std::min(blx, cx[id] + u.min_dxb); bux = std::max(bux, cx[id] + u.max_dxb);
                bly = std::min(bly, cy[id] + u.min_dyb); buy = std::max(buy, cy[id] + u.max_dyb);
            }
        }
        auto span = [&](double a0, double a1, double b0, double b1) {
            if (ht && !hb) return a1 - a0;
            if (!ht && hb) return b1 - b0;
            double full = std::max(a1, b1) - std::min(a0, b0);
            return use_bi ? std::max(full, (a1 - a0) + (b1 - b0)) : full;
        };
        return span(tlx, tux, blx, bux) + span(tly, tuy, bly, buy);
    };

    for (bool use_bi : {true, false}) {
        std::vector<double> gz;
        double w = computeNetBiHPWLAndFDA(uinsts, cx, cy, delta, z_max, use_bi, true, fda_w, gz);
        CHECK(std::abs(w - bruteBiHPWL(delta, use_bi)) < 1e-12);
        for (size_t k = 0; k < uinsts.size(); ++k) {
            auto d_top = delta; d_top[uinsts[k].inst_id] = 1;
            auto d_bot = delta; d_bot[uinsts[k].inst_id] = 0;
            const double ref = fda_w * (4.0 / z_max) * (bruteBiHPWL(d_top, use_bi) - bruteBiHPWL(d_bot, use_bi));
            CHECK(std::abs(gz[k] - ref) < 1e-12);
        }
    }

    std::cout << "[PASS] testBiHPWLAndFDAExactness\n";
}

static void testStrategyAndModeSelection() {
    Design d = parseDesign(repoPath("benchmarks/synthetic/synth_hetero_200.txt"));

    auto t3d = resolveStrategies("true3d", d, 42);
    CHECK(t3d.size() == 1);
    CHECK(t3d[0].init_mode == InitMode::True3D);
    CHECK(t3d[0].gp.use_bihpwl && t3d[0].gp.use_fda && t3d[0].gp.use_3d_fft);
    CHECK(t3d[0].run_stage2);

    auto t3dd = resolveStrategies("true3d_direct", d, 42);
    CHECK(t3dd.size() == 1 && t3dd[0].init_mode == InitMode::True3D && !t3dd[0].run_stage2);

    auto s2d = resolveStrategies("shrunk2d", d, 42);
    CHECK(s2d.size() == 1 && s2d[0].name == "s2d-d0.8-c22" && s2d[0].init_mode == InitMode::Shrunk2D);

    auto s2dc40 = resolveStrategies("s2d_c40", d, 42);
    CHECK(s2dc40.size() == 1 && s2dc40[0].name == "s2d-lowcut");

    auto pinden = resolveStrategies("pinden", d, 42);
    CHECK(pinden.size() == 1 && pinden[0].name == "pinden-d0.0-c25" && pinden[0].init_mode == InitMode::PinDensity);

    auto port = resolveStrategies("portfolio", d, 42);
    CHECK(port.size() == 8);
    bool has_true3d_in_port = false;
    for (const auto& s : port) if (s.init_mode == InitMode::True3D) has_true3d_in_port = true;
    CHECK(has_true3d_in_port);

    auto pub = resolveStrategies("public_portfolio", d, 42);
    CHECK(pub.size() == 5);
    bool has_true3d_in_pub = false;
    for (const auto& s : pub) if (s.init_mode == InitMode::True3D) has_true3d_in_pub = true;
    CHECK(has_true3d_in_pub);

    auto s2dbal = resolveStrategies("s2d-balanced", d, 42);
    CHECK(s2dbal.size() == 1 && s2dbal[0].name == "s2d-balanced");

    CHECK_THROWS(resolveStrategies("tru3d", d, 42), std::invalid_argument);
    CHECK_THROWS(resolveStrategies("typo", d, 42), std::invalid_argument);

    std::cout << "[PASS] testStrategyAndModeSelection\n";
}

static void testPartitionLegalizeTerminalDetailedProperties() {
    Design d = parseDesign(repoPath("benchmarks/synthetic/synth_hetero_200.txt"));
    GlobalPlacerParams gp;
    gp.seed = 42;
    gp.verbose = false;
    gp.max_iters_stage1 = 450;
    auto st = runStage1True3D(d, gp);

    auto checkUtilFeasible = [&](const std::vector<Die>& die) {
        Area ta = 0, ba = 0;
        for (int32_t i = 0; i < d.numInsts(); ++i) {
            if (die[i] == Die::Top) ta += d.cellArea(i, Die::Top);
            else ba += d.cellArea(i, Die::Bottom);
        }
        CHECK(ta <= d.maxArea(Die::Top));
        CHECK(ba <= d.maxArea(Die::Bottom));
    };

    auto die1 = discretizePartition(d, st, false);
    checkUtilFeasible(die1);

    auto die2 = pinDensityPartition(d, 0.998, 1.0, false);
    checkUtilFeasible(die2);

    auto die3 = localBinPinDensityPartition(d, st, 8, 1.0, 0.998, false);
    checkUtilFeasible(die3);

    PartitionParams pp;
    pp.verbose = false;
    double rel_gain = refinePartitionGeometryAware(d, st, die1, pp);
    checkUtilFeasible(die1);
    CHECK(std::isfinite(rel_gain));
    CHECK(rel_gain >= -1e-6);

    Placement pl;
    pl.init(d);
    pl.inst_die = die1;
    legalizePlacement(d, st, pl, false);

    TerminalPlacerParams tp;
    tp.verbose = false;
    placeTerminals(d, pl, tp);

    EvalResult before = evaluate(d, pl);
    CHECK(before.legal);

    DetailedPlacerParams dp;
    dp.verbose = false;
    runDetailedPlacement(d, pl, dp);

    EvalResult after = evaluate(d, pl);
    CHECK(after.legal);
    CHECK(after.total_hpwl <= before.total_hpwl);

    std::cout << "[PASS] testPartitionLegalizeTerminalDetailedProperties (HPWL "
              << before.total_hpwl << " -> " << after.total_hpwl << ")\n";
}

static void testEndToEndModesOnSynthetic() {
    Design tiny = parseDesign(repoPath("benchmarks/synthetic/tiny_hetero_8.txt"));
    Placement p_tiny = solveSmallDesign(tiny, 42, false);
    CHECK(evaluate(tiny, p_tiny).legal);

    Design d = parseDesign(repoPath("benchmarks/synthetic/synth_hetero_200.txt"));
    for (const char* mode : {"true3d", "true3d_direct", "shrunk2d", "pinden"}) {
        auto specs = resolveStrategies(mode, d, 42);
        RunReport rep;
        Placement pl = runSingleStrategy(d, specs[0], false, &rep);
        EvalResult ev = evaluate(d, pl);
        CHECK(ev.legal);
        CHECK(!rep.stages.empty());
    }
    std::cout << "[PASS] testEndToEndModesOnSynthetic\n";
}

static int runCmd(const std::string& cmd) {
    int rc = std::system(cmd.c_str());
    if (rc == -1) return -1;
    return WIFEXITED(rc) ? WEXITSTATUS(rc) : -1;
}

static void testCLIRobustness() {
    const std::string bin = PLACER3D_BINARY_PATH;
    const std::string inp = repoPath("benchmarks/synthetic/synth_hetero_200.txt");
    const std::string o1 = "/tmp/placer3d_cli_1.out";
    const std::string o2 = "/tmp/placer3d_cli_2.out";
    const std::string o3 = "/tmp/placer3d_cli_3.out";
    const std::string jm = "/tmp/placer3d_cli_metrics.json";

    // Invalid mode, threads, seed must fail with non-zero exit
    CHECK(runCmd("\"" + bin + "\" \"" + inp + "\" \"" + o1 + "\" --mode tru3d --quiet 2>/dev/null") != 0);
    CHECK(runCmd("\"" + bin + "\" \"" + inp + "\" \"" + o1 + "\" --threads 0 --quiet 2>/dev/null") != 0);
    CHECK(runCmd("\"" + bin + "\" \"" + inp + "\" \"" + o1 + "\" --seed -5 --quiet 2>/dev/null") != 0);

    // Valid true3d + metrics JSON
    CHECK(runCmd("\"" + bin + "\" \"" + inp + "\" \"" + o1 + "\" --mode true3d --threads 2 --metrics-json \"" + jm + "\" --quiet") == 0);
    CHECK(std::filesystem::exists(jm));
    Design d = parseDesign(inp);
    CHECK(evaluate(d, parsePlacement(d, o1)).legal);

    // Deterministic portfolio across two runs with --time-limit
    CHECK(runCmd("\"" + bin + "\" \"" + inp + "\" \"" + o2 + "\" --mode portfolio --threads 2 --time-limit 60 --seed 42 --quiet") == 0);
    CHECK(runCmd("\"" + bin + "\" \"" + inp + "\" \"" + o3 + "\" --mode portfolio --threads 2 --time-limit 60 --seed 42 --quiet") == 0);
    CHECK(filesByteEqual(o2, o3));
    CHECK(evaluate(d, parsePlacement(d, o2)).legal);

    std::remove(o1.c_str());
    std::remove(o2.c_str());
    std::remove(o3.c_str());
    std::remove(jm.c_str());

    std::cout << "[PASS] testCLIRobustness\n";
}

static void testOptionalContestAssets() {
    const std::string c1_path = repoPath("testcase/public/Problem B_case1_0506.txt");
    if (!std::filesystem::exists(c1_path)) {
        std::cout << "[SKIP] testOptionalContestAssets (contest testcase not present)\n";
        return;
    }

    Design d = parseDesign(c1_path);
    CHECK(d.numInsts() == 8 && d.numNets() == 6);
    Placement pl;
    pl.init(d);
    pl.inst_die[0] = Die::Top;    pl.inst_x[0] = 0;  pl.inst_y[0] = 0;
    pl.inst_die[1] = Die::Top;    pl.inst_x[1] = 7;  pl.inst_y[1] = 0;
    pl.inst_die[2] = Die::Top;    pl.inst_x[2] = 0;  pl.inst_y[2] = 10;
    pl.inst_die[6] = Die::Top;    pl.inst_x[6] = 0;  pl.inst_y[6] = 20;
    pl.inst_die[3] = Die::Bottom; pl.inst_x[3] = 0;  pl.inst_y[3] = 0;
    pl.inst_die[4] = Die::Bottom; pl.inst_x[4] = 12; pl.inst_y[4] = 0;
    pl.inst_die[5] = Die::Bottom; pl.inst_x[5] = 0;  pl.inst_y[5] = 15;
    pl.inst_die[7] = Die::Bottom; pl.inst_x[7] = 16; pl.inst_y[7] = 15;
    CHECK(pl.updateCrossingFlags(d) == 2);
    pl.term_x[2] = 8;  pl.term_y[2] = 8;
    pl.term_x[3] = 19; pl.term_y[3] = 8;
    EvalResult res = evaluate(d, pl);
    CHECK(res.legal && res.total_hpwl == 193 && computeHPWL(d, pl) == 193);

    // Round-trip
    writePlacement(d, pl, "/tmp/test_placer3d_rt.out");
    EvalResult res2 = evaluate(d, parsePlacement(d, "/tmp/test_placer3d_rt.out"));
    CHECK(res2.legal && res2.total_hpwl == 193);
    std::remove("/tmp/test_placer3d_rt.out");

    // Spacing violation vs diagonal spacing legal
    pl.term_x[3] = 18;
    CHECK(!evaluate(d, pl).legal);
    pl.term_x[3] = 19; pl.term_y[3] = 12;
    EvalResult rd = evaluate(d, pl);
    CHECK(rd.legal && rd.total_hpwl == 185);

    // Small solver + single-row DP
    Placement ps = solveSmallDesign(d, 42, false);
    EvalResult evs = evaluate(d, ps);
    CHECK(evs.legal && evs.total_hpwl <= 100);
    optimizeSingleRowPositions(d, Die::Top, ps);
    optimizeSingleRowPositions(d, Die::Bottom, ps);
    EvalResult evs2 = evaluate(d, ps);
    CHECK(evs2.legal && evs2.total_hpwl <= evs.total_hpwl);

    const std::string c4_path = repoPath("testcase/public/Problem B_case4_0524.txt");
    if (std::filesystem::exists(c4_path)) {
        Design d4 = parseDesign(c4_path);
        CHECK(d4.numInsts() == 220845 && d4.numNets() == 220071);
    }

    std::cout << "[PASS] testOptionalContestAssets (case1 HPWL=" << evs2.total_hpwl << ")\n";
}

int main() {
    omp_set_num_threads(2);
    testParserValidation();
    testEvaluatorEdgeCases();
    testElectrostaticField2D();
    testElectrostaticField3D();
    testBiHPWLAndFDAExactness();
    testStrategyAndModeSelection();
    testPartitionLegalizeTerminalDetailedProperties();
    testEndToEndModesOnSynthetic();
    testCLIRobustness();
    testOptionalContestAssets();
    std::cout << "All unit tests passed!\n";
    return 0;
}
