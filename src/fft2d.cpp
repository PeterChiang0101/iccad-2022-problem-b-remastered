#include "placer3d/fft2d.hpp"

#include <cmath>
#include <stdexcept>

namespace placer3d {

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

bool isPowerOfTwo(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

void fftInPlace(std::vector<std::complex<double>>& a,
                int n,
                const std::vector<int>& bitrev,
                const std::vector<std::complex<double>>& tw) {
    for (int i = 0; i < n; ++i) {
        int j = bitrev[i];
        if (i < j) std::swap(a[i], a[j]);
    }
    int tw_offset = 0;
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; ++j) {
                const auto u = a[i + j];
                const auto v = a[i + j + half] * tw[tw_offset + j];
                a[i + j]        = u + v;
                a[i + j + half] = u - v;
            }
        }
        tw_offset += half;
    }
}

}  // namespace

void ElectrostaticField2D::Plan1D::build(int len) {
    if (!isPowerOfTwo(len)) {
        throw std::invalid_argument("ElectrostaticField2D requires power-of-2 grid dimensions");
    }
    n = len;
    bitrev.resize(n);
    int logn = 0;
    while ((1 << logn) < n) ++logn;
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < logn; ++b) {
            if (i & (1 << b)) r |= (1 << (logn - 1 - b));
        }
        bitrev[i] = r;
    }

    fft_tw.clear();
    ifft_tw.clear();
    fft_tw.reserve(n);
    ifft_tw.reserve(n);
    for (int l = 2; l <= n; l <<= 1) {
        const int half = l >> 1;
        for (int j = 0; j < half; ++j) {
            const double ang = 2.0 * kPi * j / l;
            fft_tw.emplace_back(std::cos(ang), -std::sin(ang));
            ifft_tw.emplace_back(std::cos(ang), +std::sin(ang));
        }
    }

    dct_tw.resize(n);
    idct_tw.resize(n);
    for (int u = 0; u < n; ++u) {
        const double ang = kPi * u / (2.0 * n);
        dct_tw[u]  = std::complex<double>(std::cos(ang), -std::sin(ang));
        idct_tw[u] = std::complex<double>(std::cos(ang), +std::sin(ang));
    }
}

void ElectrostaticField2D::dct2_1d(const double* in, double* out, int n,
                                   const std::vector<int>& bitrev,
                                   const std::vector<std::complex<double>>& fft_tw,
                                   const std::vector<std::complex<double>>& dct_tw,
                                   std::vector<std::complex<double>>& buf) {
    const int half = n >> 1;
    for (int k = 0; k < half; ++k) {
        buf[k]         = std::complex<double>(in[2 * k], 0.0);
        buf[n - 1 - k] = std::complex<double>(in[2 * k + 1], 0.0);
    }
    fftInPlace(buf, n, bitrev, fft_tw);
    for (int u = 0; u < n; ++u) {
        const auto z = buf[u] * dct_tw[u];
        out[u] = z.real();
    }
}

void ElectrostaticField2D::idct2_1d(const double* in, double* out, int n,
                                    const std::vector<int>& bitrev,
                                    const std::vector<std::complex<double>>& ifft_tw,
                                    const std::vector<std::complex<double>>& idct_tw,
                                    std::vector<std::complex<double>>& buf) {
    for (int u = 0; u < n; ++u) {
        buf[u] = in[u] * idct_tw[u];
    }
    fftInPlace(buf, n, bitrev, ifft_tw);
    const int half = n >> 1;
    for (int k = 0; k < half; ++k) {
        out[2 * k]     = buf[k].real();
        out[2 * k + 1] = buf[n - 1 - k].real();
    }
}

void ElectrostaticField2D::idst2_1d(const double* in, double* out, int n,
                                    const std::vector<int>& bitrev,
                                    const std::vector<std::complex<double>>& ifft_tw,
                                    const std::vector<std::complex<double>>& idct_tw,
                                    std::vector<std::complex<double>>& buf) {
    buf[0] = std::complex<double>(0.0, 0.0);
    for (int u = 1; u < n; ++u) {
        buf[u] = in[u] * idct_tw[u];
    }
    fftInPlace(buf, n, bitrev, ifft_tw);
    const int half = n >> 1;
    for (int k = 0; k < half; ++k) {
        out[2 * k]     =  buf[k].imag();
        out[2 * k + 1] = -buf[n - 1 - k].imag();
    }
}

ElectrostaticField2D::ElectrostaticField2D(int nx, int ny, double width, double height) {
    init(nx, ny, width, height);
}

void ElectrostaticField2D::init(int nx, int ny, double width, double height) {
    nx_     = nx;
    ny_     = ny;
    width_  = width;
    height_ = height;

    plan_x_.build(nx_);
    plan_y_.build(ny_);

    const size_t total = static_cast<size_t>(nx_) * static_cast<size_t>(ny_);
    inv_lap_.assign(total, 0.0);
    mult_ex_.assign(total, 0.0);
    mult_ey_.assign(total, 0.0);
    buf_a_.assign(total, 0.0);
    buf_b_.assign(total, 0.0);
    buf_c_.assign(total, 0.0);

    const double scale = 1.0 / (static_cast<double>(nx_) * static_cast<double>(ny_));
    for (int v = 0; v < ny_; ++v) {
        const double cv = (v == 0) ? 1.0 : 2.0;
        const double wv = kPi * v / height_;
        for (int u = 0; u < nx_; ++u) {
            const size_t idx = static_cast<size_t>(v) * nx_ + u;
            if (u == 0 && v == 0) {
                inv_lap_[idx] = 0.0;
                mult_ex_[idx] = 0.0;
                mult_ey_[idx] = 0.0;
                continue;
            }
            const double cu = (u == 0) ? 1.0 : 2.0;
            const double wu = kPi * u / width_;
            const double denom = wu * wu + wv * wv;
            const double il = (cu * cv * scale) / denom;
            inv_lap_[idx] = il;
            mult_ex_[idx] = wu * il;
            mult_ey_[idx] = wv * il;
        }
    }
}

void ElectrostaticField2D::solve(const std::vector<double>& rho,
                                 std::vector<double>& ex,
                                 std::vector<double>& ey,
                                 std::vector<double>* phi) {
    const size_t total = static_cast<size_t>(nx_) * static_cast<size_t>(ny_);
    if (ex.size() != total) ex.resize(total);
    if (ey.size() != total) ey.resize(total);
    if (phi && phi->size() != total) phi->resize(total);

    const int max_n = std::max(nx_, ny_);

    // 1. Forward 2D DCT-II: first along x (rows), then along y (columns)
    // buf_a_ holds intermediate (DCT along x), buf_b_ holds full 2D DCT coefficients
#pragma omp parallel if (total >= 4096)
    {
        std::vector<std::complex<double>> cbuf(max_n);
        std::vector<double> col_in(ny_), col_out(ny_);

#pragma omp for schedule(static)
        for (int k = 0; k < ny_; ++k) {
            const size_t off = static_cast<size_t>(k) * nx_;
            dct2_1d(rho.data() + off, buf_a_.data() + off, nx_,
                    plan_x_.bitrev, plan_x_.fft_tw, plan_x_.dct_tw, cbuf);
        }

#pragma omp for schedule(static)
        for (int u = 0; u < nx_; ++u) {
            for (int k = 0; k < ny_; ++k) {
                col_in[k] = buf_a_[static_cast<size_t>(k) * nx_ + u];
            }
            dct2_1d(col_in.data(), col_out.data(), ny_,
                    plan_y_.bitrev, plan_y_.fft_tw, plan_y_.dct_tw, cbuf);
            for (int v = 0; v < ny_; ++v) {
                buf_b_[static_cast<size_t>(v) * nx_ + u] = col_out[v];
            }
        }

        // 2. Compute Ex = IDST_x(IDCT_y(mult_ex * C))
#pragma omp for schedule(static)
        for (int u = 0; u < nx_; ++u) {
            for (int v = 0; v < ny_; ++v) {
                const size_t idx = static_cast<size_t>(v) * nx_ + u;
                col_in[v] = buf_b_[idx] * mult_ex_[idx];
            }
            idct2_1d(col_in.data(), col_out.data(), ny_,
                     plan_y_.bitrev, plan_y_.ifft_tw, plan_y_.idct_tw, cbuf);
            for (int k = 0; k < ny_; ++k) {
                buf_c_[static_cast<size_t>(k) * nx_ + u] = col_out[k];
            }
        }

#pragma omp for schedule(static)
        for (int k = 0; k < ny_; ++k) {
            const size_t off = static_cast<size_t>(k) * nx_;
            idst2_1d(buf_c_.data() + off, ex.data() + off, nx_,
                     plan_x_.bitrev, plan_x_.ifft_tw, plan_x_.idct_tw, cbuf);
        }

        // 3. Compute Ey = IDCT_x(IDST_y(mult_ey * C))
#pragma omp for schedule(static)
        for (int u = 0; u < nx_; ++u) {
            for (int v = 0; v < ny_; ++v) {
                const size_t idx = static_cast<size_t>(v) * nx_ + u;
                col_in[v] = buf_b_[idx] * mult_ey_[idx];
            }
            idst2_1d(col_in.data(), col_out.data(), ny_,
                     plan_y_.bitrev, plan_y_.ifft_tw, plan_y_.idct_tw, cbuf);
            for (int k = 0; k < ny_; ++k) {
                buf_c_[static_cast<size_t>(k) * nx_ + u] = col_out[k];
            }
        }

#pragma omp for schedule(static)
        for (int k = 0; k < ny_; ++k) {
            const size_t off = static_cast<size_t>(k) * nx_;
            idct2_1d(buf_c_.data() + off, ey.data() + off, nx_,
                     plan_x_.bitrev, plan_x_.ifft_tw, plan_x_.idct_tw, cbuf);
        }

        // 4. Optionally compute Phi = IDCT_x(IDCT_y(inv_lap * C))
        if (phi != nullptr) {
#pragma omp for schedule(static)
            for (int u = 0; u < nx_; ++u) {
                for (int v = 0; v < ny_; ++v) {
                    const size_t idx = static_cast<size_t>(v) * nx_ + u;
                    col_in[v] = buf_b_[idx] * inv_lap_[idx];
                }
                idct2_1d(col_in.data(), col_out.data(), ny_,
                         plan_y_.bitrev, plan_y_.ifft_tw, plan_y_.idct_tw, cbuf);
                for (int k = 0; k < ny_; ++k) {
                    buf_c_[static_cast<size_t>(k) * nx_ + u] = col_out[k];
                }
            }

#pragma omp for schedule(static)
            for (int k = 0; k < ny_; ++k) {
                const size_t off = static_cast<size_t>(k) * nx_;
                idct2_1d(buf_c_.data() + off, phi->data() + off, nx_,
                         plan_x_.bitrev, plan_x_.ifft_tw, plan_x_.idct_tw, cbuf);
            }
        }
    }
}

}  // namespace placer3d
