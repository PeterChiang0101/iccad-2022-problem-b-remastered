#include "placer3d/evaluator.hpp"
#include "placer3d/parser.hpp"
#include "placer3d/small_solver.hpp"
#include "placer3d/strategy.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <omp.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace placer3d;

namespace {

bool parsePositiveInt(const char* s, int& out) {
    if (!s || !*s) return false;
    int val = 0;
    const size_t len = std::strlen(s);
    auto [ptr, ec] = std::from_chars(s, s + len, val);
    if (ec != std::errc() || ptr != s + len || val <= 0) return false;
    out = val;
    return true;
}

bool parseUInt32(const char* s, uint32_t& out) {
    if (!s || !*s || s[0] == '-') return false;
    uint32_t val = 0;
    const size_t len = std::strlen(s);
    auto [ptr, ec] = std::from_chars(s, s + len, val);
    if (ec != std::errc() || ptr != s + len) return false;
    out = val;
    return true;
}

bool parseNonNegDouble(const char* s, double& out) {
    if (!s || !*s) return false;
    char* end = nullptr;
    double val = std::strtod(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(val) || val < 0.0) return false;
    out = val;
    return true;
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out.append("\\n");
        else if (c == '\r') out.append("\\r");
        else if (c == '\t') out.append("\\t");
        else out.push_back(c);
    }
    return out;
}

void writeAtomicPlacement(const Design& design, const Placement& pl, const std::string& path) {
    const std::string tmp = path + ".tmp." + std::to_string(getpid());
    writePlacement(design, pl, tmp);
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        writePlacement(design, pl, path);
    }
}

void printProfile(const RunReport& rep) {
    std::printf("  [Profile] strategy=%s init=%s total=%.2fs\n",
                rep.strategy_name.c_str(), initModeName(rep.init_mode), rep.total_sec);
    for (const auto& sm : rep.stages) {
        std::printf("    %-20s %8.2fs", sm.stage.c_str(), sm.elapsed_sec);
        if (sm.iters >= 0) std::printf("  iters=%d", sm.iters);
        if (sm.overflow >= 0.0) std::printf("  ovf=%.3f", sm.overflow);
        if (sm.hpwl >= 0) std::printf("  HPWL=%lld", static_cast<long long>(sm.hpwl));
        if (sm.terms >= 0) std::printf("  terms=%d", sm.terms);
        std::printf("\n");
    }
}

void writeMetricsJson(const std::string& path,
                      const std::string& input_path,
                      const std::string& mode,
                      int threads,
                      uint32_t seed,
                      double total_sec,
                      const EvalResult& ev,
                      const std::string& winner_name,
                      const RunReport* single_rep) {
    std::ofstream ofs(path);
    if (!ofs) return;
    ofs << "{\n";
    ofs << "  \"input\": \"" << jsonEscape(input_path) << "\",\n";
    ofs << "  \"mode\": \"" << jsonEscape(mode) << "\",\n";
    ofs << "  \"winner\": \"" << jsonEscape(winner_name) << "\",\n";
    ofs << "  \"threads\": " << threads << ",\n";
    ofs << "  \"seed\": " << seed << ",\n";
    ofs << "  \"elapsed_sec\": " << total_sec << ",\n";
    ofs << "  \"legal\": " << (ev.legal ? "true" : "false") << ",\n";
    ofs << "  \"hpwl\": " << ev.total_hpwl << ",\n";
    ofs << "  \"top_hpwl\": " << ev.top_hpwl << ",\n";
    ofs << "  \"bot_hpwl\": " << ev.bot_hpwl << ",\n";
    ofs << "  \"num_terms\": " << ev.num_terms << ",\n";
    ofs << "  \"num_top\": " << ev.num_top << ",\n";
    ofs << "  \"num_bot\": " << ev.num_bot << ",\n";
    ofs << "  \"stages\": [";
    if (single_rep) {
        for (size_t i = 0; i < single_rep->stages.size(); ++i) {
            const auto& sm = single_rep->stages[i];
            if (i > 0) ofs << ",";
            ofs << "\n    {\"stage\": \"" << jsonEscape(sm.stage) << "\""
                << ", \"elapsed_sec\": " << sm.elapsed_sec
                << ", \"iters\": " << sm.iters
                << ", \"overflow\": " << sm.overflow
                << ", \"hpwl\": " << sm.hpwl
                << ", \"terms\": " << sm.terms << "}";
        }
        if (!single_rep->stages.empty()) ofs << "\n  ";
    }
    ofs << "]\n}\n";
}

void printUsage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.txt> <output.txt> [options]\n"
              << "Options:\n"
              << "  --threads N           Positive OpenMP thread budget (default: min(128, max_threads))\n"
              << "  --mode M              " << supportedModesHelp() << "\n"
              << "  --seed S              Non-negative uint32 random seed (default: 42)\n"
              << "  --time-limit T        Time limit in seconds; 0 = unlimited (default: 0)\n"
              << "  --ablation A          Override True-3D WL model: plain|bihpwl_nofda|plain_fda|bihpwl_fda\n"
              << "  --profile             Print per-stage runtime and convergence profile\n"
              << "  --metrics-json PATH   Write machine-readable run metrics to JSON\n"
              << "  --quiet               Suppress progress logs\n"
              << "  -h, --help            Show this help message\n";
}

std::string createTempFile() {
    char tmpl[] = "/tmp/placer3d_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        throw std::runtime_error("mkstemp() failed for portfolio worker");
    }
    close(fd);
    return std::string(tmpl);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && (std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0)) {
        printUsage(argv[0]);
        return 0;
    }
    if (argc < 3) {
        printUsage(argv[0]);
        return 1;
    }

    std::string input_path  = argv[1];
    std::string output_path = argv[2];
    Config cfg;
    cfg.num_threads = std::min(128, std::max(1, omp_get_max_threads()));
    std::string mode = "portfolio";
    double time_limit = 0.0;
    std::string ablation;
    bool show_profile = false;
    std::string metrics_json;

    for (int i = 3; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "-h") == 0 || std::strcmp(arg, "--help") == 0) {
            printUsage(argv[0]);
            return 0;
        } else if (std::strcmp(arg, "--threads") == 0) {
            if (i + 1 >= argc || !parsePositiveInt(argv[++i], cfg.num_threads)) {
                std::cerr << "Invalid value for --threads (expected positive integer)\n";
                return 1;
            }
        } else if (std::strcmp(arg, "--mode") == 0) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --mode\n";
                return 1;
            }
            mode = argv[++i];
        } else if (std::strcmp(arg, "--seed") == 0) {
            if (i + 1 >= argc || !parseUInt32(argv[++i], cfg.seed)) {
                std::cerr << "Invalid value for --seed (expected non-negative uint32)\n";
                return 1;
            }
        } else if (std::strcmp(arg, "--time-limit") == 0) {
            if (i + 1 >= argc || !parseNonNegDouble(argv[++i], time_limit)) {
                std::cerr << "Invalid value for --time-limit (expected non-negative seconds)\n";
                return 1;
            }
        } else if (std::strcmp(arg, "--ablation") == 0) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --ablation\n";
                return 1;
            }
            ablation = argv[++i];
            if (ablation != "plain" && ablation != "bihpwl_nofda" &&
                ablation != "plain_fda" && ablation != "bihpwl_fda") {
                std::cerr << "Invalid --ablation '" << ablation
                          << "' (expected plain|bihpwl_nofda|plain_fda|bihpwl_fda)\n";
                return 1;
            }
        } else if (std::strcmp(arg, "--profile") == 0) {
            show_profile = true;
        } else if (std::strcmp(arg, "--metrics-json") == 0) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --metrics-json\n";
                return 1;
            }
            metrics_json = argv[++i];
        } else if (std::strcmp(arg, "--quiet") == 0) {
            cfg.verbose = false;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            printUsage(argv[0]);
            return 1;
        }
    }

    const auto t_start = std::chrono::steady_clock::now();

    try {
        Design design = parseDesign(input_path);
        Placement best_pl;
        EvalResult best_eval;
        best_eval.legal = false;
        best_eval.total_hpwl = std::numeric_limits<HPWL>::max();
        std::string winner_name;
        RunReport single_rep;
        const RunReport* single_rep_ptr = nullptr;

        if (design.numInsts() <= 16) {
            // Still validate --mode even for small designs so typos are rejected!
            (void)resolveStrategies(mode, design, cfg.seed);
            if (cfg.verbose) {
                std::printf("[placer3d] Loaded %s: %d insts, %d nets, die %dx%d, strategy=small-solver, threads=%d\n",
                            input_path.c_str(), design.numInsts(), design.numNets(),
                            design.dieW(), design.dieH(), cfg.num_threads);
            }
            omp_set_num_threads(std::min(16, cfg.num_threads));
            best_pl = solveSmallDesign(design, cfg.seed, cfg.verbose);
            best_eval = evaluate(design, best_pl);
            winner_name = "small-solver";
        } else {
            auto specs = resolveStrategies(mode, design, cfg.seed);
            if (!ablation.empty()) {
                for (auto& s : specs) {
                    if (ablation == "plain") {
                        s.gp.use_bihpwl = false; s.gp.use_fda = false;
                    } else if (ablation == "bihpwl_nofda") {
                        s.gp.use_bihpwl = true;  s.gp.use_fda = false;
                    } else if (ablation == "plain_fda") {
                        s.gp.use_bihpwl = false; s.gp.use_fda = true;
                    } else if (ablation == "bihpwl_fda") {
                        s.gp.use_bihpwl = true;  s.gp.use_fda = true;
                    }
                }
            }

            if (cfg.verbose) {
                std::printf("[placer3d] Loaded %s: %d insts, %d nets, die %dx%d, mode=%s (%zu strat), threads=%d",
                            input_path.c_str(), design.numInsts(), design.numNets(),
                            design.dieW(), design.dieH(), mode.c_str(), specs.size(), cfg.num_threads);
                if (specs.size() == 1) {
                    std::printf(", strategy=%s, init=%s", specs[0].name.c_str(), initModeName(specs[0].init_mode));
                }
                if (time_limit > 0.0) std::printf(", time_limit=%.1fs", time_limit);
                std::printf("\n");
            }

            const int num_strats = static_cast<int>(specs.size());
            if (num_strats == 1) {
                omp_set_num_threads(std::min(32, cfg.num_threads));
                best_pl = runSingleStrategy(design, specs[0], cfg.verbose,
                                            (show_profile || !metrics_json.empty()) ? &single_rep : nullptr);
                best_eval = evaluate(design, best_pl);
                winner_name = specs[0].name;
                if (show_profile || !metrics_json.empty()) single_rep_ptr = &single_rep;
                if (show_profile) printProfile(single_rep);
            } else {
                // Bounded fork-based portfolio: never launch more simultaneous workers than thread budget.
                const int max_concurrent = std::max(1, std::min(num_strats, cfg.num_threads));
                const int inner_threads  = std::max(1, std::min(16, cfg.num_threads / max_concurrent));

                if (cfg.verbose) {
                    std::printf("  [Portfolio] Running %d strategies (max_concurrent=%d, inner_threads=%d)\n",
                                num_strats, max_concurrent, inner_threads);
                }

                struct ActiveWorker {
                    pid_t pid;
                    int strat_idx;
                    std::string tmp_file;
                };
                std::vector<ActiveWorker> active;
                int next_idx = 0;
                int best_idx = -1;
                bool timed_out = false;

                auto launchOne = [&](int s) {
                    std::string tmp_file = createTempFile();
                    std::fflush(stdout);
                    std::fflush(stderr);
                    pid_t pid = fork();
                    if (pid == 0) {
                        omp_set_num_threads(inner_threads);
                        const auto ts0 = std::chrono::steady_clock::now();
                        bool ok = false;
                        EvalResult ev;
                        ev.legal = false;
                        ev.total_hpwl = std::numeric_limits<HPWL>::max();
                        try {
                            Placement cand = runSingleStrategy(design, specs[s], false);
                            ev = evaluate(design, cand);
                            if (ev.legal) {
                                writePlacement(design, cand, tmp_file);
                                ok = true;
                            }
                        } catch (const std::exception& ex) {
                            std::fprintf(stderr, "  [Portfolio] %-16s FAILED: %s\n",
                                         specs[s].name.c_str(), ex.what());
                            std::fflush(stderr);
                        }
                        const double dt = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - ts0).count();
                        if (cfg.verbose) {
                            std::printf("  [Portfolio] %-16s | %-7s | %s | HPWL=%12lld | Terms=%6d | %.2fs\n",
                                        specs[s].name.c_str(),
                                        initModeName(specs[s].init_mode),
                                        ev.legal ? "LEGAL  " : "ILLEGAL",
                                        ev.legal ? static_cast<long long>(ev.total_hpwl) : -1LL,
                                        ev.legal ? ev.num_terms : 0, dt);
                            std::fflush(stdout);
                        }
                        _exit(ok ? 0 : 1);
                    } else if (pid > 0) {
                        active.push_back(ActiveWorker{pid, s, std::move(tmp_file)});
                    } else {
                        std::remove(tmp_file.c_str());
                        throw std::runtime_error("fork() failed for portfolio worker");
                    }
                };

                auto processFinished = [&](pid_t done_pid, int status) {
                    for (size_t k = 0; k < active.size(); ++k) {
                        if (active[k].pid != done_pid) continue;
                        const int s = active[k].strat_idx;
                        const std::string tf = std::move(active[k].tmp_file);
                        active.erase(active.begin() + static_cast<ptrdiff_t>(k));

                        if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
                            try {
                                Placement cand = parsePlacement(design, tf);
                                EvalResult ev = evaluate(design, cand);
                                if (ev.legal &&
                                    (ev.total_hpwl < best_eval.total_hpwl ||
                                     (ev.total_hpwl == best_eval.total_hpwl && s < best_idx))) {
                                    best_eval = ev;
                                    best_pl = std::move(cand);
                                    best_idx = s;
                                    winner_name = specs[s].name;
                                    writeAtomicPlacement(design, best_pl, output_path);
                                }
                            } catch (const std::exception& ex) {
                                std::cerr << "  [Portfolio] Warning: failed reading output for "
                                          << specs[s].name << ": " << ex.what() << "\n";
                            }
                        }
                        std::remove(tf.c_str());
                        break;
                    }
                };

                try {
                    while (next_idx < num_strats || !active.empty()) {
                        while (!timed_out && next_idx < num_strats &&
                               static_cast<int>(active.size()) < max_concurrent) {
                            launchOne(next_idx++);
                        }
                        if (active.empty()) break;

                        if (time_limit > 0.0) {
                            const double elapsed_now = std::chrono::duration<double>(
                                std::chrono::steady_clock::now() - t_start).count();
                            if (elapsed_now >= time_limit) {
                                timed_out = true;
                                if (cfg.verbose) {
                                    std::printf("  [Portfolio] Time limit %.1fs reached; terminating %zu active worker(s)\n",
                                                time_limit, active.size());
                                }
                                for (const auto& w : active) kill(w.pid, SIGTERM);
                                const auto kill_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                                while (!active.empty() && std::chrono::steady_clock::now() < kill_deadline) {
                                    int status = 0;
                                    pid_t done = waitpid(-1, &status, WNOHANG);
                                    if (done > 0) processFinished(done, status);
                                    else usleep(25000);
                                }
                                for (const auto& w : active) kill(w.pid, SIGKILL);
                                while (!active.empty()) {
                                    int status = 0;
                                    pid_t done = waitpid(-1, &status, 0);
                                    if (done > 0) processFinished(done, status);
                                    else break;
                                }
                                break;
                            }
                            int status = 0;
                            pid_t done = waitpid(-1, &status, WNOHANG);
                            if (done > 0) {
                                processFinished(done, status);
                            } else {
                                usleep(50000);
                            }
                        } else {
                            int status = 0;
                            pid_t done = waitpid(-1, &status, 0);
                            if (done > 0) processFinished(done, status);
                            else break;
                        }
                    }
                } catch (...) {
                    for (const auto& w : active) {
                        kill(w.pid, SIGKILL);
                        int st = 0;
                        waitpid(w.pid, &st, 0);
                        std::remove(w.tmp_file.c_str());
                    }
                    throw;
                }

                if (best_idx >= 0 && cfg.verbose) {
                    std::printf("  [Portfolio] Winner: %s (HPWL=%lld)%s\n",
                                winner_name.c_str(),
                                static_cast<long long>(best_eval.total_hpwl),
                                timed_out ? " [time-limited]" : "");
                }
            }
        }

        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        if (!best_eval.legal) {
            std::cerr << "[ERROR] Internal legality check FAILED: " << best_eval.error_msg << "\n";
            if (!metrics_json.empty()) {
                writeMetricsJson(metrics_json, input_path, mode, cfg.num_threads, cfg.seed,
                                 elapsed, best_eval, winner_name, single_rep_ptr);
            }
            return 2;
        }

        writeAtomicPlacement(design, best_pl, output_path);

        if (!metrics_json.empty()) {
            writeMetricsJson(metrics_json, input_path, mode, cfg.num_threads, cfg.seed,
                             elapsed, best_eval, winner_name, single_rep_ptr);
        }

        if (cfg.verbose) {
            std::printf("[placer3d] DONE in %.2fs | LEGAL | winner=%s | HPWL=%lld (Top=%lld, Bot=%lld) | Terms=%d\n",
                        elapsed,
                        winner_name.c_str(),
                        static_cast<long long>(best_eval.total_hpwl),
                        static_cast<long long>(best_eval.top_hpwl),
                        static_cast<long long>(best_eval.bot_hpwl),
                        best_eval.num_terms);
        }
    } catch (const std::exception& ex) {
        std::cerr << "[FATAL] " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
