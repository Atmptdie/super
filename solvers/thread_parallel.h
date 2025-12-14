#pragma once

#include <omp.h>
#include <mpi.h>
#include <fstream>
#include <string>
#include <utility>

#include <data.h>
#include <initial.h>
#include <solvers/model.h>


class OMPSolver {
public:
    OMPSolver(int num_threads) : num_threads_{num_threads} {
    }

    Solution Solve(const NetParams& net_params, const Coefs& coefs,
                   const SolverParams& solver_params) const {

        std::cerr << "OMPSolver(" << num_threads_ << ") started" << std::endl;
        std::cerr << "Setting number of threads to " << num_threads_ << std::endl;
        omp_set_num_threads(num_threads_);

        const Dimensions& net_size = net_params.net_size;
        const int kMaxIters = (net_size.M - 1) * (net_size.N - 1);
        std::cerr << "max number of iteations: " << kMaxIters << std::endl;

        Matrix w(net_size);  // zeros
        State current_state(net_size);
        current_state.r = coefs.F;
        current_state.inv_op = GetInvOperatorMatrix(net_params, coefs);

        for (int iter = 0; iter < kMaxIters; ++iter) {
            StorageType diff_sq = Step(net_params, coefs, &current_state, &w);

            auto delta = solver_params.delta;
            if (diff_sq < delta * delta) {
                std::cerr << "Converged after " << iter + 1 << " iterations\n";
                return Solution{w};
            }
        }

        std::cerr << "Reached maximum number of iterations: " << kMaxIters << '\n';
        return Solution{w};
    }

    static StorageType Step(const NetParams& net_params, const Coefs& coefs, State* prev_state,
                            Matrix* prev_w) {
        auto& r = prev_state->r;
        auto& p = prev_state->p;
        auto& Ap = prev_state->Ap;
        auto& z = prev_state->z;
        auto& dot_z_r = prev_state->dot_z_r;
        auto& alpha = prev_state->alpha;
        auto& w = *prev_w;
        const auto& inv_op = prev_state->inv_op;
        const auto& size = net_params.net_size;

        MatApplyParallel(&r, Ap, [alpha](StorageType first, StorageType second) {
            return first - second * alpha;
        });

        ApplyOperator(inv_op, r, &z);

        StorageType dor_z_r_prev = dot_z_r;
        dot_z_r = DotParallel(z, r);

        StorageType beta = dot_z_r / dor_z_r_prev;
        MatApplyParallel(
            &p, z, [beta](StorageType first, StorageType second) { return first * beta + second; });

        ApplyDiffOperator(net_params, coefs, p, &Ap);
        alpha = dot_z_r / Dot(Ap, p);

        StorageType diff_sq = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(+ : diff_sq)
        for (int j = 0; j <= size.N; ++j) {
            for (int i = 0; i <= size.M; ++i) {
                StorageType step = p.Get(i, j) * alpha;
                diff_sq += step * step;
                w.Set(i, j, w.Get(i, j) + step);
            }
        }

        return diff_sq;
    }

    static void ApplyOperator(const Matrix& op, const Matrix& input, Matrix* out) {
        const Dimensions& size = input.GetSize();

#pragma omp parallel for schedule(static) collapse(2)
        for (int j = 1; j < size.N; ++j) {
            for (int i = 1; i < size.M; ++i) {
                out->Set(i, j, input.Get(i, j) * op.Get(i, j));
            }
        }
    }

    static void ApplyDiffOperator(const NetParams& net_params, const Coefs& coefs,
                                  const Matrix& input, Matrix* out) {
        const Point& step = net_params.step;
        const Dimensions& size = net_params.net_size;

        Point inv_step_sq = {1 / (step.x * step.x), 1 / (step.y * step.y)};

        const auto& A = coefs.A;
        const auto& B = coefs.B;

        const auto& w = input;

#pragma omp parallel for schedule(static) collapse(2)
        for (int j = 1; j < size.N; ++j) {
            for (int i = 1; i < size.M; ++i) {
                StorageType value =
                    -inv_step_sq.x * (A.Get(i + 1, j) * (w.Get(i + 1, j) - w.Get(i, j)) -
                                      A.Get(i, j) * (w.Get(i, j) - w.Get(i - 1, j)));

                value = value - inv_step_sq.y * (B.Get(i, j + 1) * (w.Get(i, j + 1) - w.Get(i, j)) -
                                                 B.Get(i, j) * (w.Get(i, j) - w.Get(i, j - 1)));

                out->Set(i, j, value);
            }
        }
    }

    static Matrix GetInvOperatorMatrix(const NetParams& net_params, const Coefs& coefs) {
        const Point& step = net_params.step;
        const Dimensions& size = net_params.net_size;

        Matrix op(size);
        Point inv_step_sq = {1 / (step.x * step.x), 1 / (step.y * step.y)};

        const Matrix& A = coefs.A;
        const Matrix& B = coefs.B;

#pragma omp parallel for schedule(static) collapse(2)
        for (int j = 1; j < size.N; ++j) {
            for (int i = 1; i < size.M; ++i) {
                StorageType value = (A.Get(i + 1, j) + A.Get(i, j)) * inv_step_sq.x +
                                    (B.Get(i, j + 1) + B.Get(i, j)) * inv_step_sq.y;
                op.Set(i, j, 1 / value);
            }
        }

        return op;
    }

private:
    int num_threads_;
};