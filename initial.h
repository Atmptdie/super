#pragma once

#include <algorithm>

#include <data.h>
#include <geometry.h>

struct Coefs {
    Matrix A, B, F;

    Coefs(int M, int N) : A(M, N), B(M, N), F(M, N) {
    }

    Coefs(const Dimensions& size) : A(size), B(size), F(size) {
    }

    void Init(Coefs&& other) {
        A.Init(std::move(other.A));
        B.Init(std::move(other.B));
        F.Init(std::move(other.F));
    }
};

template <class Func>
void InitMatrix(Matrix* matrix, const NetParams& params, Func coefs_extractor) {
    const Point& start = params.border.left_low;
    const Point& step = params.step;
    const Dimensions& size = params.net_size;

    for (int j = 1; j <= size.N; ++j) {
        for (int i = 1; i <= size.M; ++i) {
            StorageType x = start.x + step.x * (i - 0.5);
            StorageType y = start.y + step.y * (j - 0.5);

            matrix->Set(i, j, coefs_extractor({x, y}));
        }
    }
}

template <class Func>
void InitMatrixParallel(Matrix* matrix, const NetParams& params, Func coefs_extractor) {
    const Point& start = params.border.left_low;
    const Point& step = params.step;
    const Dimensions& size = params.net_size;

#pragma omp parallel for schedule(static) collapse(2)
    for (int j = 1; j <= size.N; ++j) {
        for (int i = 1; i <= size.M; ++i) {
            StorageType x = start.x + step.x * (i - 0.5);
            StorageType y = start.y + step.y * (j - 0.5);

            matrix->Set(i, j, coefs_extractor({x, y}));
        }
    }
}

Coefs GetCoefsTriangleArea(const NetParams& params) {
    std::cerr << "Getting coefs for triangle area" << std::endl;

    // const Triangle& area = std::get<Triangle>(params.area);
    const Triangle& area = params.area;
    const Point& step = params.step;

    auto AB = GetLineEquation(area.A, area.B);
    auto BC = GetLineEquation(area.B, area.C);
    // auto AC = GetLineEquation(area.A, area.C);
    StorageType inv_eps = 1 / params.eps;

    const auto custom_a_coefs_extractor = [&AB, &BC, &inv_eps, &step](const Point& start) {
        Point end = {start.x, start.y + step.y};
        StorageType ratio;

        if (start.x < 0) {
            ratio = GetLineIntersectionVertical(start, end, BC);
        } else {
            ratio = GetLineIntersectionVertical(start, end, AB);
        }

        return ratio + (1 - ratio) * inv_eps;
    };

    const auto custom_b_coefs_extractor = [&AB, &BC, &inv_eps, &step](const Point& start) {
        Point end = {start.x + step.x, start.y};
        StorageType ratio;

        if (start.x < 0) {
            ratio = 1.0 - GetLineIntersectionHorizontal(start, end, BC);
        } else {
            ratio = GetLineIntersectionHorizontal(start, end, AB);
        }

        return ratio + (1 - ratio) * inv_eps;
    };

    const auto custom_f_coefs_extractor = [&area, &step](const Point& start) {
        Rectangle rect{start, start + step};
        return GetRectTriangleIntersectionArea(rect, area) / (step.x * step.y);
    };

    const Dimensions& size = params.net_size;
    Coefs result(size);
    std::cerr << "initializing A" << std::endl;
    InitMatrix(&(result.A), params, custom_a_coefs_extractor);

    std::cerr << "initializing B\n";
    InitMatrix(&(result.B), params, custom_b_coefs_extractor);

    std::cerr << "initializing F\n";
    InitMatrixParallel(&(result.F), params, custom_f_coefs_extractor);

    return result;
}

Coefs GetCoefs(const NetParams& params) {
    return GetCoefsTriangleArea(params);
    // return std::visit(
    //     [&params](auto&& arg) -> Coefs {
    //         using T = std::decay_t<decltype(arg)>;
    //         if constexpr (std::is_same_v<T, Triangle>) {
    //             return GetCoefsTriangleArea(params);
    //         } else {
    //             throw std::runtime_error{"Not implemented this area type!"};
    //         }
    //     },
    //     params.area);
}