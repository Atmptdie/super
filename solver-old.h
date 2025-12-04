
#pragma once

#include <omp.h>
#include <mpi.h>
#include <fstream>
#include <string>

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

    // State(int M, int N) : r(M, N), z(M, N), p(M, N), Ap(M, N), inv_op(M, N) {
    // }

    explicit State(const Dimensions& dims) : r(dims), z(dims), p(dims), Ap(dims), inv_op(dims) {
    }
};

class PlainSolver {
public:
    static Solution Solve(const NetParams& net_params, const Coefs& coefs,
                          const SolverParams& solver_params) {
        std::cerr << "PlainSolver started" << std::endl;

        const auto& net_size = net_params.net_size;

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

        MatApply(&r, Ap,
                 [alpha](StorageType first, StorageType second) { return first - second * alpha; });

        ApplyOperator(inv_op, r, &z);  // solution to the Dz = r

        StorageType dor_z_r_prev = dot_z_r;
        dot_z_r = Dot(z, r);

        StorageType beta = dot_z_r / dor_z_r_prev;

        MatApply(&p, z,
                 [beta](StorageType first, StorageType second) { return first * beta + second; });

        ApplyDiffOperator(net_params, coefs, p, &Ap);
        alpha = dot_z_r / Dot(Ap, p);

        StorageType diff_sq = 0.0;
        MatApply(&w, p, [&diff_sq, alpha](StorageType first, StorageType second) {
            StorageType step = second * alpha;
            diff_sq += step * step;
            return first + step;
        });

        return diff_sq;
    }

    static void ApplyOperator(const Matrix& op, const Matrix& input, Matrix* out) {
        const Dimensions& full_size = input.GetActualSize();
        for (int j = 0; j < full_size.N; ++j) {
            for (int i = 0; i < full_size.M; ++i) {
                out->Set(i, j, input.Get(i, j) * op.Get(i, j));
            }
        }
    }

    static void ApplyDiffOperator(const NetParams& net_params, const Coefs& coefs,
                                  const Matrix& input, Matrix* out) {
        const auto& step = net_params.step;
        const Dimensions& size = net_params.net_size;
        Point inv_step_sq = {1 / (step.x * step.x), 1 / (step.y * step.y)};

        const auto& A = coefs.A;
        const auto& B = coefs.B;

        const auto& w = input;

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

        for (int j = 1; j < size.N; ++j) {
            for (int i = 1; i < size.M; ++i) {
                StorageType value = (A.Get(i + 1, j) + A.Get(i, j)) * inv_step_sq.x +
                                    (B.Get(i, j + 1) + B.Get(i, j)) * inv_step_sq.y;
                op.Set(i, j, 1 / value);
            }
        }

        return op;
    }
};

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

template <class Solver>
class MPISolver {
public:
    MPISolver() {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &num_procs_);

        assert(num_procs_ % 2 == 0);
    }

    explicit MPISolver(int num_threads) : local_solver_(num_threads) {
        MPISolver();
    }

    Solution Solve(const NetParams& net_params, const Coefs& coefs,
                   const SolverParams& solver_params) const {

        if (!rank_) {
            std::cerr << "Starting MPISolver with " << num_procs_ << " workers" << std::endl;
            std::cerr << "Splitting coefs.." << std::endl;
            std::cerr.flush();
        }

        Coefs local_coefs = SplitData(coefs, net_params);
        NetParams local_params = GetLocalParams(net_params);

        if (!rank_) {
            std::cerr << "Starting solution" << std::endl;
            std::cerr.flush();
        }

        Solution local_solution = LocalSolve(local_params, local_coefs, solver_params);

        MPI_Barrier(MPI_COMM_WORLD);

        return GatherSolutions(local_solution, net_params);
    }

    Solution LocalSolve(const NetParams& local_params, const Coefs& local_coefs,
                        const SolverParams& solver_params) const {
        const Dimensions& net_size = local_params.net_size;
        const int kMaxIters = (net_size.M - 1) * (net_size.N - 1);

        Matrix w(net_size);  // zeros
        State current_state(net_size);
        current_state.r = local_coefs.F;
        current_state.inv_op = local_solver_.GetInvOperatorMatrix(local_params, local_coefs);

        for (int iter = 0; iter < kMaxIters; ++iter) {

            StorageType diff_sq = local_solver_.Step(local_params, local_coefs, &current_state, &w);
            StorageType diff_sq_sum = 0;

            MPI_Allreduce(&diff_sq, &diff_sq_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            auto delta = solver_params.delta;
            if (diff_sq_sum < delta * delta) {
                if (!rank_) {
                    std::cerr << "Converged after " << iter + 1 << " iterations" << std::endl;
                }
                return Solution{w};
            }
            ExchangeBoundary(&w);
            for (int rank = 0; rank < num_procs_; ++rank) {
                if (rank_ == rank) {
                    std::ofstream out(std::string("w-") + std::to_string(rank));
                    out << "rank=" << rank << ", w=" << std::endl;
                    w.Print(out);
                }
            }
        }

        std::cerr << "[rank=" << rank_ << "]"
                  << "Reached maximum number of iterations: " << kMaxIters << std::endl;
        return Solution{w};
    }

    void ExchangeBoundary(Matrix* w) const {
        const Dimensions& full_size = w->GetActualSize();
        int tag = 42;
        MPI_Request send_requests[2];
        MPI_Request recv_requests[2];

        int send_count = 0;
        int recv_count = 0;

        const int kOffsetOne = full_size.M;
        const int kOffsetOneRev = full_size.M * (full_size.N - 2);

        std::vector<StorageType> buffer_prev(full_size.M);
        std::vector<StorageType> buffer_next(full_size.M);

        if (rank_ > 0) {
            MPI_Isend(w->data() + kOffsetOne, full_size.M, MPI_DOUBLE, rank_ - 1, tag,
                      MPI_COMM_WORLD, &send_requests[send_count++]);
        }

        if (rank_ < num_procs_ - 1) {
            MPI_Isend(w->data() + kOffsetOneRev, full_size.M, MPI_DOUBLE, rank_ + 1, tag,
                      MPI_COMM_WORLD, &send_requests[send_count++]);
        }
        if (rank_ > 0) {
            MPI_Irecv(buffer_prev.data(), full_size.M, MPI_DOUBLE, rank_ - 1, tag, MPI_COMM_WORLD,
                      &recv_requests[recv_count++]);
        }

        if (rank_ < num_procs_ - 1) {
            MPI_Irecv(buffer_next.data(), full_size.M, MPI_DOUBLE, rank_ + 1, tag, MPI_COMM_WORLD,
                      &recv_requests[recv_count++]);
        }

        MPI_Waitall(send_count, send_requests, MPI_STATUSES_IGNORE);
        MPI_Waitall(recv_count, recv_requests, MPI_STATUSES_IGNORE);

        for (int i = 0; i < full_size.M; ++i) {
            w->Set(i, 0, buffer_prev[i]);
            w->Set(i, full_size.N - 1, buffer_next[i]);
        }
    }

    Solution GatherSolutions(const Solution& local_solution, const NetParams& global_params) const {
        const Dimensions& size = global_params.net_size;
        const Dimensions& full_local_size = local_solution.w.GetActualSize();
        Matrix global_w(size);

        // solutions intersect, so skipping the last row in each (except the last)
        int send_count = full_local_size.M * (full_local_size.N - 1);
        if (rank_ == num_procs_ - 1) {
            send_count = full_local_size.M * full_local_size.N;
        }

        std::vector<int> recv_counts(num_procs_, send_count);
        std::vector<int> displacemenets(num_procs_);
        recv_counts[num_procs_ - 1] = full_local_size.M * full_local_size.N;
        if (!rank_) {
            displacemenets[0] = 0;
            for (int worker = 1; worker < num_procs_; ++worker) {
                displacemenets[worker] = displacemenets[worker - 1] + recv_counts[worker - 1];
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        MPI_Gatherv(local_solution.w.data(), send_count, MPI_DOUBLE, global_w.data(),
                    recv_counts.data(), displacemenets.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        return Solution{global_w};
    }

    // returns splitted coefs for parallel solving
    // rank=0 must have calculated coefs
    // other workers will ignore them and only receive their part
    Coefs SplitData(const Coefs& coefs, const NetParams& net_params) const {
        const Dimensions& size = net_params.net_size;
        assert(size.N % num_procs_ == 0);

        int per_proc_rows = size.N / num_procs_;

        std::vector<int> send_counts(num_procs_);
        std::vector<int> displacements(num_procs_);
        Coefs local_coefs(Dimensions{size.M, per_proc_rows});

        const Dimensions& local_size = local_coefs.A.GetActualSize();

        if (!rank_) {
            displacements[0] = 0;
            send_counts[0] = local_size.M * local_size.N;
            for (int worker_num = 1; worker_num < num_procs_; ++worker_num) {
                // intersecting regions for countinuity
                displacements[worker_num] =
                    displacements[worker_num - 1] + send_counts[worker_num - 1] - local_size.M;

                // extra row for boundry conditions
                send_counts[worker_num] = local_size.N * local_size.M;
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        int recv_count = local_size.M * local_size.N;

        MPI_Scatterv(coefs.A.data(), send_counts.data(), displacements.data(), MPI_DOUBLE,
                     local_coefs.A.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(coefs.B.data(), send_counts.data(), displacements.data(), MPI_DOUBLE,
                     local_coefs.B.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(coefs.F.data(), send_counts.data(), displacements.data(), MPI_DOUBLE,
                     local_coefs.F.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        std::cerr << "[rank=" << rank_ << "]Got coefs!" << std::endl;

        return local_coefs;
    }

    NetParams GetLocalParams(const NetParams& net_params) const {
        // not actually cutting border and area
        // it's not really relevant here
        NetParams local_params{net_params};
        local_params.net_size = {net_params.net_size.M, net_params.net_size.N / num_procs_};
        return local_params;
    }

private:
    int rank_;
    int num_procs_;
    Solver local_solver_;
};
