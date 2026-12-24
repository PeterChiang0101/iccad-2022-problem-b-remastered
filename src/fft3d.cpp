#include "placer3d/fft3d.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace placer3d {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

}  // namespace

ElectrostaticField3D::ElectrostaticField3D(int nx, int ny, int nz,
                                           double width, double height, double depth) {
    init(nx, ny, nz, width, height, depth);
}

void ElectrostaticField3D::init(int nx, int ny, int nz,
                                double width, double height, double depth) {
    if (width <= 0.0 || height <= 0.0 || depth <= 0.0) {
        throw std::invalid_argument("ElectrostaticField3D requires positive domain dimensions");
    }
    nx_ = nx;
    ny_ = ny;
    nz_ = nz;
    width_  = width;
    height_ = height;
    depth_  = depth;

    plan_x_.build(nx_);
    plan_y_.build(ny_);
    plan_z_.build(nz_);

    const size_t total = static_cast<size_t>(nx_) * static_cast<size_t>(ny_) * static_cast<size_t>(nz_);
    inv_lap_.assign(total, 0.0);
    mult_ex_.assign(total, 0.0);
    mult_ey_.assign(total, 0.0);
    mult_ez_.assign(total, 0.0);
    buf_a_.assign(total, 0.0);
    buf_b_.assign(total, 0.0);
    buf_c_.assign(total, 0.0);

    const double scale = 1.0 / static_cast<double>(total);
    for (int w = 0; w < nz_; ++w) {
        const double cw = (w == 0) ? 1.0 : 2.0;
        const double ww = kPi * w / depth_;
        const size_t w_off = static_cast<size_t>(w) * ny_ * nx_;
        for (int v = 0; v < ny_; ++v) {
            const double cv = (v == 0) ? 1.0 : 2.0;
            const double wv = kPi * v / height_;
            const size_t vw_off = w_off + static_cast<size_t>(v) * nx_;
            for (int u = 0; u < nx_; ++u) {
                const size_t i = vw_off + u;
                if (u == 0 && v == 0 && w == 0) {
                    inv_lap_[i] = 0.0;
                    mult_ex_[i] = 0.0;
                    mult_ey_[i] = 0.0;
                    mult_ez_[i] = 0.0;
                    continue;
                }
                const double cu = (u == 0) ? 1.0 : 2.0;
                const double wu = kPi * u / width_;
                const double denom = wu * wu + wv * wv + ww * ww;
                const double il = (cu * cv * cw * scale) / denom;
                inv_lap_[i] = il;
                mult_ex_[i] = wu * il;
                mult_ey_[i] = wv * il;
                mult_ez_[i] = ww * il;
            }
        }
    }
}

void ElectrostaticField3D::solve(const std::vector<double>& rho,
                                 std::vector<double>& ex,
                                 std::vector<double>& ey,
                                 std::vector<double>& ez,
                                 std::vector<double>* phi) {
    const size_t plane = static_cast<size_t>(nx_) * static_cast<size_t>(ny_);
    const size_t total = plane * static_cast<size_t>(nz_);
    if (rho.size() != total) {
        throw std::invalid_argument("ElectrostaticField3D::solve density size mismatch");
    }
    if (ex.size() != total) ex.resize(total);
    if (ey.size() != total) ey.resize(total);
    if (ez.size() != total) ez.resize(total);
    if (phi && phi->size() != total) phi->resize(total);

    const int max_n = std::max({nx_, ny_, nz_});

    // Helper: apply spectral multiplier and run inverse 3D transform (x, y, z)
    // `sx`: true => IDST along x, false => IDCT along x (and similarly for sy, sz).
    // Note: buf_c_ holds the forward 3D DCT coefficients C[u,v,w].
#pragma omp parallel if (total >= 4096)
    {
        std::vector<std::complex<double>> cbuf(max_n);
        std::vector<double> line_in(max_n), line_out(max_n);

        // 1. Forward 3D DCT-II: x -> y -> z
        // 1a. Along x (rho -> buf_a_)
#pragma omp for schedule(static) collapse(2)
        for (int l = 0; l < nz_; ++l) {
            for (int k = 0; k < ny_; ++k) {
                const size_t off = (static_cast<size_t>(l) * ny_ + k) * nx_;
                ElectrostaticField2D::dct2_1d(rho.data() + off, buf_a_.data() + off, nx_,
                                              plan_x_.bitrev, plan_x_.fft_tw, plan_x_.dct_tw, cbuf);
            }
        }

        // 1b. Along y (buf_a_ -> buf_b_)
#pragma omp for schedule(static) collapse(2)
        for (int l = 0; l < nz_; ++l) {
            for (int u = 0; u < nx_; ++u) {
                const size_t l_off = static_cast<size_t>(l) * plane;
                for (int k = 0; k < ny_; ++k) {
                    line_in[k] = buf_a_[l_off + static_cast<size_t>(k) * nx_ + u];
                }
                ElectrostaticField2D::dct2_1d(line_in.data(), line_out.data(), ny_,
                                              plan_y_.bitrev, plan_y_.fft_tw, plan_y_.dct_tw, cbuf);
                for (int v = 0; v < ny_; ++v) {
                    buf_b_[l_off + static_cast<size_t>(v) * nx_ + u] = line_out[v];
                }
            }
        }

        // 1c. Along z (buf_b_ -> buf_c_)
#pragma omp for schedule(static) collapse(2)
        for (int v = 0; v < ny_; ++v) {
            for (int u = 0; u < nx_; ++u) {
                const size_t uv = static_cast<size_t>(v) * nx_ + u;
                for (int l = 0; l < nz_; ++l) {
                    line_in[l] = buf_b_[static_cast<size_t>(l) * plane + uv];
                }
                ElectrostaticField2D::dct2_1d(line_in.data(), line_out.data(), nz_,
                                              plan_z_.bitrev, plan_z_.fft_tw, plan_z_.dct_tw, cbuf);
                for (int w = 0; w < nz_; ++w) {
                    buf_c_[static_cast<size_t>(w) * plane + uv] = line_out[w];
                }
            }
        }

        auto runInverse = [&](const std::vector<double>& mult, bool sin_x, bool sin_y, bool sin_z,
                              std::vector<double>& out) {
            // z inverse: buf_c_ * mult -> buf_a_
#pragma omp for schedule(static) collapse(2)
            for (int v = 0; v < ny_; ++v) {
                for (int u = 0; u < nx_; ++u) {
                    const size_t uv = static_cast<size_t>(v) * nx_ + u;
                    for (int w = 0; w < nz_; ++w) {
                        const size_t idx = static_cast<size_t>(w) * plane + uv;
                        line_in[w] = buf_c_[idx] * mult[idx];
                    }
                    if (sin_z) {
                        ElectrostaticField2D::idst2_1d(line_in.data(), line_out.data(), nz_,
                                                       plan_z_.bitrev, plan_z_.ifft_tw, plan_z_.idct_tw, cbuf);
                    } else {
                        ElectrostaticField2D::idct2_1d(line_in.data(), line_out.data(), nz_,
                                                       plan_z_.bitrev, plan_z_.ifft_tw, plan_z_.idct_tw, cbuf);
                    }
                    for (int l = 0; l < nz_; ++l) {
                        buf_a_[static_cast<size_t>(l) * plane + uv] = line_out[l];
                    }
                }
            }

            // y inverse: buf_a_ -> buf_b_
#pragma omp for schedule(static) collapse(2)
            for (int l = 0; l < nz_; ++l) {
                for (int u = 0; u < nx_; ++u) {
                    const size_t l_off = static_cast<size_t>(l) * plane;
                    for (int v = 0; v < ny_; ++v) {
                        line_in[v] = buf_a_[l_off + static_cast<size_t>(v) * nx_ + u];
                    }
                    if (sin_y) {
                        ElectrostaticField2D::idst2_1d(line_in.data(), line_out.data(), ny_,
                                                       plan_y_.bitrev, plan_y_.ifft_tw, plan_y_.idct_tw, cbuf);
                    } else {
                        ElectrostaticField2D::idct2_1d(line_in.data(), line_out.data(), ny_,
                                                       plan_y_.bitrev, plan_y_.ifft_tw, plan_y_.idct_tw, cbuf);
                    }
                    for (int k = 0; k < ny_; ++k) {
                        buf_b_[l_off + static_cast<size_t>(k) * nx_ + u] = line_out[k];
                    }
                }
            }

            // x inverse: buf_b_ -> out
#pragma omp for schedule(static) collapse(2)
            for (int l = 0; l < nz_; ++l) {
                for (int k = 0; k < ny_; ++k) {
                    const size_t off = (static_cast<size_t>(l) * ny_ + k) * nx_;
                    if (sin_x) {
                        ElectrostaticField2D::idst2_1d(buf_b_.data() + off, out.data() + off, nx_,
                                                       plan_x_.bitrev, plan_x_.ifft_tw, plan_x_.idct_tw, cbuf);
                    } else {
                        ElectrostaticField2D::idct2_1d(buf_b_.data() + off, out.data() + off, nx_,
                                                       plan_x_.bitrev, plan_x_.ifft_tw, plan_x_.idct_tw, cbuf);
                    }
                }
            }
        };

        runInverse(mult_ex_, true,  false, false, ex);
        runInverse(mult_ey_, false, true,  false, ey);
        runInverse(mult_ez_, false, false, true,  ez);
        if (phi != nullptr) {
            runInverse(inv_lap_, false, false, false, *phi);
        }
    }
}

}  // namespace placer3d
