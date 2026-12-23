#pragma once

#include <complex>
#include <cstdint>
#include <vector>

namespace placer3d {

// Fast OpenMP-parallel 2D Poisson / Electrostatic solver with Neumann boundary conditions
// using radix-2 FFT-based DCT-II, IDCT-II (DCT-III), and IDST-II (DST-III).
//
// Solves:  - (d^2 phi / dx^2 + d^2 phi / dy^2) = rho(x, y)   (with DC component zeroed)
// Outputs: ex = -d phi / dx,  ey = -d phi / dy,  and optionally phi.
//
// Grid indexing: idx(j, k) = k * nx + j, where j in [0, nx) is x-bin, k in [0, ny) is y-bin.
class ElectrostaticField2D {
public:
    ElectrostaticField2D() = default;
    ElectrostaticField2D(int nx, int ny, double width, double height);

    void init(int nx, int ny, double width, double height);

    int nx() const noexcept { return nx_; }
    int ny() const noexcept { return ny_; }
    double width() const noexcept { return width_; }
    double height() const noexcept { return height_; }
    double binW() const noexcept { return width_ / nx_; }
    double binH() const noexcept { return height_ / ny_; }

    // Given bin density rho (size nx * ny), computes ex, ey (and phi if phi != nullptr).
    void solve(const std::vector<double>& rho,
               std::vector<double>& ex,
               std::vector<double>& ey,
               std::vector<double>* phi = nullptr);

    // 1D transforms exposed for unit testing
    static void dct2_1d(const double* in, double* out, int n,
                        const std::vector<int>& bitrev,
                        const std::vector<std::complex<double>>& fft_tw,
                        const std::vector<std::complex<double>>& dct_tw,
                        std::vector<std::complex<double>>& buf);

    static void idct2_1d(const double* in, double* out, int n,
                         const std::vector<int>& bitrev,
                         const std::vector<std::complex<double>>& ifft_tw,
                         const std::vector<std::complex<double>>& idct_tw,
                         std::vector<std::complex<double>>& buf);

    static void idst2_1d(const double* in, double* out, int n,
                         const std::vector<int>& bitrev,
                         const std::vector<std::complex<double>>& ifft_tw,
                         const std::vector<std::complex<double>>& idct_tw,
                         std::vector<std::complex<double>>& buf);

private:
    struct Plan1D {
        int n = 0;
        std::vector<int> bitrev;
        std::vector<std::complex<double>> fft_tw;   // e^{-i 2pi k / len}
        std::vector<std::complex<double>> ifft_tw;  // e^{+i 2pi k / len}
        std::vector<std::complex<double>> dct_tw;   // e^{-i pi u / (2n)}
        std::vector<std::complex<double>> idct_tw;  // e^{+i pi u / (2n)}

        void build(int len);
    };

    int nx_ = 0;
    int ny_ = 0;
    double width_  = 1.0;
    double height_ = 1.0;

    Plan1D plan_x_;
    Plan1D plan_y_;

    // Precomputed spectral multipliers (size nx * ny)
    std::vector<double> inv_lap_;   // c_u c_v / (nx ny (wu^2 + wv^2))
    std::vector<double> mult_ex_;   // wu * inv_lap_
    std::vector<double> mult_ey_;   // wv * inv_lap_

    // Reusable work buffers (size nx * ny)
    std::vector<double> buf_a_;
    std::vector<double> buf_b_;
    std::vector<double> buf_c_;
};

}  // namespace placer3d
