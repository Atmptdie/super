#pragma once

#include <data.h>
#include <initial.h>

struct SolverParams {
    double delta;
};

struct Solution {
    Matrix w;
};

struct State {
    StorageType dot_z_r = 1;
    StorageType alpha = 0;
    Matrix r;
    Matrix z;
    Matrix p;
    Matrix Ap;
    Matrix inv_op;

    explicit State(const Dimensions& dims) : r(dims), z(dims), p(dims), Ap(dims), inv_op(dims) {
    }
};