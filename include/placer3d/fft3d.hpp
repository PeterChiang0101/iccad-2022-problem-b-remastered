#pragma once

#include "placer3d/fft2d.hpp"

#include <cstddef>
#include <vector>

namespace placer3d {

// Fast OpenMP-parallel 3D Poisson / Electrostatic solver with Neumann boundary conditions
// using radix-2 FFT-based DCT-II, IDCT-II, and IDST-II (reusing ElectrostaticField2D kernels).
//
// Solves:  - (d^2 phi / dx^2 + d^2 phi / dy^2 + d^2 phi / dz^2) = rho(x, y, z)  (DC zeroed)
// Outputs: ex = -d phi / dx,  ey = -d phi / dy,  ez = -d phi / dz,  and optionally phi.
//
// Grid indexing: idx(j, k, l) = (size_t(l) * ny + k) * nx + j
// where j in [0, nx) is x-bin, k in [0, ny) is y-bin, l in [0, nz) is z-bin.
class ElectrostaticField3D {
public:
    ElectrostaticField3D() = default;
    ElectrostaticField3D(int nx, int ny, int nz, double width, double height, double depth);

    void init(int nx, int ny, int nz, double width, double height, double depth);

    int nx() const noexcept { return nx_; }
    int ny() const noexcept { return ny_; }
    int nz() const noexcept { return nz_; }
    double width() const noexcept { return width_; }
    double height() const noexcept { return height_; }
    double depth() const noexcept { return depth_; }
    double binW() const noexcept { return width_ / nx_; }
    double binH() const noexcept { return height_ / ny_; }
    double binD() const noexcept { return depth_ / nz_; }

    size_t idx(int j, int k, int l) const noexcept {
        return (static_cast<size_t>(l) * ny_ + k) * nx_ + j;
    }

    // Given bin density rho (size nx * ny * nz), computes ex, ey, ez (and phi if non-null).
    void solve(const std::vector<double>& rho,
               std::vector<double>& ex,
               std::vector<double>& ey,
               std::vector<double>& ez,
               std::vector<double>* phi = nullptr);

private:
    int nx_ = 0;
    int ny_ = 0;
    int nz_ = 0;
    double width_  = 1.0;
    double height_ = 1.0;
    double depth_  = 1.0;

    ElectrostaticField2D::Plan1D plan_x_;
    ElectrostaticField2D::Plan1D plan_y_;
    ElectrostaticField2D::Plan1D plan_z_;

    // Precomputed spectral multipliers (size nx * ny * nz)
    std::vector<double> inv_lap_;
    std::vector<double> mult_ex_;
    std::vector<double> mult_ey_;
    std::vector<double> mult_ez_;

    // Reusable work buffers (size nx * ny * nz)
    std::vector<double> buf_a_;
    std::vector<double> buf_b_;
    std::vector<double> buf_c_;
};

}  // namespace placer3d
