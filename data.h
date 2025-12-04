#pragma once

#include <array>
#include <cassert>
#include <vector>
#include <iostream>
#include <iomanip>
// #include <filesystem>
// #include <variant>
#include <fstream>

struct Dimensions {
    int M, N;
};

template <typename Numeric>
struct Vec2Impl {
    Numeric x, y;
};

using StorageType = double;
using Point = Vec2Impl<StorageType>;

constexpr StorageType kEps = 1e-9;

inline Point operator+(const Point& first, const Point& second) {
    return {first.x + second.x, first.y + second.y};
}

inline Point operator-(const Point& first, const Point& second) {
    return {first.x - second.x, first.y - second.y};
}

inline Point operator*(const Point& vec, const StorageType& scalar) {
    return {vec.x * scalar, vec.y * scalar};
}

inline Point operator*(const StorageType& scalar, const Point& vec) {
    return vec * scalar;
}

struct Polygon {
    std::vector<Point> vertices;

    double CalcArea() const {
        double area = 0.0;
        int n = vertices.size();
        for (int i = 0; i < n; i++) {
            int j = (i + 1) % n;
            area += vertices[i].x * vertices[j].y;
            area -= vertices[j].x * vertices[i].y;
        }
        return std::abs(area) / 2.0;
    }
};

struct Triangle {
    Point A, B, C;

    Polygon GetPoly() const {
        return Polygon{{{A.x, A.y}, {B.x, B.y}, {C.x, C.y}}};
    }
};

struct Rectangle {
    Point left_low;
    Point right_high;

    Polygon GetPoly() const {
        return Polygon{{{left_low.x, left_low.y},
                        {right_high.x, left_low.y},
                        {right_high.x, right_high.y},
                        {left_low.x, right_high.y}}};
    }
};

// using Area = std::variant<Triangle, Rectangle>;  // could add more
using Area = Triangle;

template <typename Numeric = StorageType>
class MatrixImpl {
public:
    using Size = Dimensions;

    MatrixImpl() = delete;

    MatrixImpl(int M, int N)
        : content_((M + 2) * (N + 2), 0), size_{M, N}, actual_size_{M + 1, N + 1} {
    }

    explicit MatrixImpl(const Size& size)
        : content_((size.M + 1) * (size.N + 1), 0),
          size_{size.M, size.N},
          actual_size_{size.M + 1, size.N + 1} {
    }

    MatrixImpl(const MatrixImpl& other)
        : content_{other.content_},
          size_{other.size_.M, other.size_.N},
          actual_size_{other.actual_size_.M, other.actual_size_.N} {
    }

    MatrixImpl(MatrixImpl&& other)
        : content_{std::move(other.content_)},
          size_{other.size_.M, other.size_.N},
          actual_size_{other.actual_size_.M, other.actual_size_.N} {
    }

    MatrixImpl& operator=(const MatrixImpl& other) {
        assert(size_.M == other.size_.M && size_.N == other.size_.N);
        content_ = other.content_;
        return *this;
    }

    MatrixImpl& operator=(MatrixImpl&& other) {
        assert(size_.M == other.size_.M && size_.N == other.size_.N);
        content_ = std::move(other.content_);
        return *this;
    }

    void Copy(const MatrixImpl& other) {
        content_ = other.content_;
        size_ = other.size_;
        actual_size_ = other.actual_size_;
    }

    void Init(MatrixImpl&& other) {
        content_ = std::move(other.content_);
        size_ = other.size_;
        actual_size_ = other.actual_size_;
    }

    int GetFlatIndex(int i, int j) const {
        return j * actual_size_.M + i;
    }

    const Numeric& Get(int i, int j) const {
        return content_[GetFlatIndex(i, j)];
    }

    Numeric* data() {
        return content_.data();
    }

    const Numeric* data() const {
        return content_.data();
    }

    void Set(int i, int j, Numeric value) {
        content_[GetFlatIndex(i, j)] = value;
    }

    const Size& GetSize() const {
        return size_;
    }

    const Size& GetActualSize() const {
        return actual_size_;
    }

    void Print() const {
        for (int j = 0; j < actual_size_.N; ++j) {
            for (int i = 0; i < actual_size_.M; ++i) {
                std::cerr << std::fixed << std::setprecision(2) << Get(i, j) << ' ';
            }

            std::cerr << '\n';
        }
    }

    void Print(std::ostream& out) const {
        for (int j = 0; j < actual_size_.N; ++j) {
            for (int i = 0; i < actual_size_.M; ++i) {
                out << std::fixed << std::setprecision(2) << Get(i, j) << ' ';
            }

            out << '\n';
        }
    }

    // void SaveCSV(const std::filesystem::path& out_path) const {
    void SaveCSV(const std::string& out_path) const {
        std::ofstream out(out_path);
        out << "i,j,value\n";
        for (int j = 0; j < actual_size_.N; ++j) {
            for (int i = 0; i < actual_size_.M; ++i) {
                out << i << "," << j << "," << Get(i, j) << "\n";
            }
        }
    }

private:
    std::vector<Numeric> content_;
    Size size_;
    Size actual_size_;
};

using Matrix = MatrixImpl<StorageType>;

template <class Func>
inline void MatApply(Matrix* dest, const Matrix& src, Func func) {
    const auto& full_size = src.GetActualSize();
    for (int j = 0; j < full_size.N; ++j) {
        for (int i = 0; i < full_size.M; ++i) {
            dest->Set(i, j, func(dest->Get(i, j), src.Get(i, j)));
        }
    }
}

template <class Func>
inline void MatApplyParallel(Matrix* dest, const Matrix& src, Func func) {
    const auto& full_size = src.GetActualSize();

#pragma omp parallel for collapse(2) schedule(static)
    for (int j = 0; j < full_size.N; ++j) {
        for (int i = 0; i < full_size.M; ++i) {
            dest->Set(i, j, func(dest->Get(i, j), src.Get(i, j)));
        }
    }
}

inline void MatSub(Matrix* dest, const Matrix& src) {
    MatApply(dest, src, [](StorageType first, StorageType second) { return first - second; });
}

inline void MatMulPlain(Matrix* dest, const Matrix& src) {
    MatApply(dest, src, [](StorageType first, StorageType second) { return first * second; });
}

inline void MatAdd(Matrix* dest, const Matrix& src) {
    MatApply(dest, src, [](StorageType first, StorageType second) { return first + second; });
}

inline StorageType Dot(const Matrix& first, const Matrix& second) {
    StorageType result = 0;
    const auto& full_size = first.GetActualSize();
    for (int j = 0; j < full_size.N; ++j) {
        for (int i = 0; i < full_size.M; ++i) {
            result += first.Get(i, j) * second.Get(i, j);
        }
    }

    return result;
}

inline StorageType DotParallel(const Matrix& first, const Matrix& second) {
    StorageType result = 0;
    const auto& full_size = first.GetActualSize();

#pragma omp parallel for reduction(+ : result) collapse(2) schedule(static)
    for (int j = 0; j < full_size.N; ++j) {
        for (int i = 0; i < full_size.M; ++i) {
            result += first.Get(i, j) * second.Get(i, j);
        }
    }

    return result;
}

struct NetParams {
    Area area;
    Rectangle border;
    Point step;
    Dimensions net_size;
    StorageType eps;

    // NetParams(const Area& _area, const Rectangle& _border) : area{_area}, border{_border} {
    NetParams(const Area& _area, const Rectangle& _border, const Dimensions& _net_size)
        : area{_area.A, _area.B, _area.C},
          border{_border.left_low, _border.right_high},
          net_size{_net_size.M, _net_size.N} {
        Point size = border.right_high - border.left_low;
        step = Point{size.x / net_size.M, size.y / net_size.N};
        StorageType step_max = std::max(step.x, step.y);
        eps = step_max * step_max;
    }
};
