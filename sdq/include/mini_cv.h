// Minimal cv::Mat-compatible shim for the QNN SD CLI.
// Implements only the subset used by the Xiaomi StableDiffusionOnDevice sources.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#define CV_8U  0
#define CV_32F 5
#define CV_32S 4

#define CV_MAKETYPE(depth, cn) (((cn) - 1) << 3 | (depth))
#define CV_MAT_DEPTH(t) ((t) & 7)
#define CV_MAT_CN(t) ((((t) >> 3) & 15) + 1)

#define CV_8UC1 CV_MAKETYPE(CV_8U, 1)
#define CV_8UC3 CV_MAKETYPE(CV_8U, 3)
#define CV_32FC1 CV_MAKETYPE(CV_32F, 1)
#define CV_32FC3 CV_MAKETYPE(CV_32F, 3)
#define CV_32FC4 CV_MAKETYPE(CV_32F, 4)

namespace cv {

struct Size {
    int width;
    int height;
    Size() : width(0), height(0) {}
    Size(int w, int h) : width(w), height(h) {}
};

template <typename T>
struct Scalar_ {
    T val[4];
    Scalar_() { val[0] = val[1] = val[2] = val[3] = 0; }
    Scalar_(T v0, T v1 = 0, T v2 = 0, T v3 = 0) { val[0] = v0; val[1] = v1; val[2] = v2; val[3] = v3; }
    T &operator[](int i) { return val[i]; }
    const T &operator[](int i) const { return val[i]; }
};
using Scalar = Scalar_<double>;

class Mat {
public:
    Mat() = default;

    Mat(int rows, int cols, int type) { create(rows, cols, type); }

    Mat(Size sz, int type) { create(sz.height, sz.width, type); }

    // wraps external memory, no copy
    Mat(int rows, int cols, int type, void *ext) {
        rows_ = rows;
        cols_ = cols;
        type_ = type;
        size_t bytes = (size_t) rows * cols * elem_size();
        data = static_cast<uchar *>(ext);
        owner_ = std::shared_ptr<uchar>(data, [](uchar *) {});
        nbytes_ = bytes;
    }

    Mat(Size sz, int type, void *ext) : Mat(sz.height, sz.width, type, ext) {}

    void create(int rows, int cols, int type) {
        rows_ = rows;
        cols_ = cols;
        type_ = type;
        nbytes_ = (size_t) rows * cols * elem_size();
        auto buf = std::make_shared<std::vector<uchar>>(nbytes_, 0);
        data = buf->data();
        owner_ = std::shared_ptr<uchar>(buf, buf->data());
    }

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int channels() const { return CV_MAT_CN(type_); }
    int type() const { return type_; }
    int depth() const { return CV_MAT_DEPTH(type_); }
    bool empty() const { return data == nullptr || nbytes_ == 0; }
    size_t total() const { return (size_t) rows_ * cols_; }
    size_t elemSize() const { return elem_size(); }

    Mat clone() const {
        Mat m;
        m.rows_ = rows_;
        m.cols_ = cols_;
        m.type_ = type_;
        m.nbytes_ = nbytes_;
        auto buf = std::make_shared<std::vector<uchar>>(nbytes_);
        std::memcpy(buf->data(), data, nbytes_);
        m.data = buf->data();
        m.owner_ = std::shared_ptr<uchar>(buf, buf->data());
        return m;
    }

    void convertTo(Mat &dst, int rtype, double alpha = 1.0, double beta = 0.0) const {
        int ddepth = CV_MAT_DEPTH(rtype);
        int cn = CV_MAT_CN(rtype);
        if (dst.empty() || dst.type() != rtype || dst.rows_ != rows_ || dst.cols_ != cols_) {
            dst.create(rows_, cols_, rtype);
        }
        int scn = channels();
        size_t total_elems = (size_t) rows_ * cols_ * cn;
        for (size_t i = 0; i < total_elems; ++i) {
            int sc = (int) (i % cn);
            if (sc >= scn) sc = scn - 1;
            size_t si = (i / cn) * scn + sc;
            double v;
            if (depth() == CV_32F) v = ((const float *) data)[si];
            else v = (double) data[si];
            v = v * alpha + beta;
            if (ddepth == CV_8U) {
                dst.data[i] = (uchar) std::min(std::max((int) std::lrint(v), 0), 255);
            } else if (ddepth == CV_32F) {
                ((float *) dst.data)[i] = (float) v;
            } else {
                ((int32_t *) dst.data)[i] = (int32_t) std::lrint(v);
            }
        }
    }

    template <typename T>
    T &at(int i0, int i1) {
        return ((T *) data)[((size_t) i0 * cols_ + i1) * channels()];
    }

    template <typename T>
    const T &at(int i0, int i1) const {
        return ((const T *) data)[((size_t) i0 * cols_ + i1) * channels()];
    }

    void release() {
        data = nullptr;
        owner_.reset();
        rows_ = cols_ = 0;
        nbytes_ = 0;
    }

    uchar *data = nullptr;

private:
    size_t elem_size() const { return depth() == CV_8U ? 1 : (depth() == CV_32F ? 4 : 4); }
    int rows_ = 0;
    int cols_ = 0;
    int type_ = 0;
    size_t nbytes_ = 0;
    std::shared_ptr<uchar> owner_;
};

inline Scalar mean(const Mat &m) {
    double sum = 0;
    size_t n = (size_t) m.rows() * m.cols() * m.channels();
    if (m.depth() == CV_32F) {
        const float *p = (const float *) m.data;
        for (size_t i = 0; i < n; ++i) sum += p[i];
    } else {
        for (size_t i = 0; i < n; ++i) sum += m.data[i];
    }
    Scalar s;
    s[0] = n ? sum / n : 0;
    return s;
}

// OpenCV-style multiply-with-carry RNG (not bit-exact with OpenCV's gaussian
// sequence, but the same generator family and distribution).
class RNG {
public:
    enum { UNIFORM = 0, NORMAL = 1 };
    explicit RNG(uint64_t seed = 0x12345) : state_(seed ? seed : 0x12345ULL) {}

    unsigned next() {
        state_ = (uint64_t) (unsigned) state_ * 4164903690U + (unsigned) (state_ >> 32);
        return (unsigned) state_;
    }

    double uniform(double a = 0.0, double b = 1.0) {
        return a + (b - a) * ((double) next() * 2.3283064365386963e-10);
    }

    double gaussian() {
        if (!has_spare_) {
            double x1, x2, w;
            do {
                x1 = 2.0 * uniform() - 1.0;
                x2 = 2.0 * uniform() - 1.0;
                w = x1 * x1 + x2 * x2;
            } while (w >= 1.0 || w == 0.0);
            w = std::sqrt((-2.0 * std::log(w)) / w);
            spare_ = x2 * w;
            has_spare_ = true;
            return x1 * w;
        }
        has_spare_ = false;
        return spare_;
    }

    void fill(Mat &m, int dist, double a = 0, double b = 1) {
        size_t n = (size_t) m.rows() * m.cols() * m.channels();
        float *p = (float *) m.data;
        for (size_t i = 0; i < n; ++i) {
            double v = (dist == NORMAL) ? gaussian() * b + a : uniform(a, b);
            p[i] = (float) v;
        }
    }

private:
    uint64_t state_;
    bool has_spare_ = false;
    double spare_ = 0;
};

} // namespace cv
