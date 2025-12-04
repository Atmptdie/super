#pragma once

#include <omp.h>
#include <mpi.h>
#include <fstream>
#include <string>
#include <utility>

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

inline void ComputePartition(int N_global, int rank, int num_procs, int& local_n_internal,
                             int& j_start_global, int& j_end_global) {
    const int total_internal = N_global - 1;
    const int base = total_internal / num_procs;
    const int rem = total_internal % num_procs;

    local_n_internal = base + (rank < rem ? 1 : 0);

    int offset = 0;
    for (int r = 0; r < rank; ++r) {
        offset += base + (r < rem ? 1 : 0);
    }

    if (local_n_internal == 0) {
        j_start_global = 1;
        j_end_global = 0;
    } else {
        j_start_global = 1 + offset;
        j_end_global = j_start_global + local_n_internal - 1;
    }
}

template <class Solver>
class MPISolver {
public:
    MPISolver() : local_solver_{} {
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &num_procs_);
    }

    MPISolver(int num_threads) : local_solver_(num_threads) {
        static_assert(std::is_same<Solver, OMPSolver>::value == true,
                      "Use num_threads with multithread solver");
        MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
        MPI_Comm_size(MPI_COMM_WORLD, &num_procs_);
        omp_set_num_threads(num_threads);
    }

    Solution Solve(const NetParams& net_params, const Coefs& coefs,
                   const SolverParams& solver_params) const {

        if (rank_ == 0) {
            std::cerr << "Starting MPISolver with " << num_procs_ << " workers" << std::endl;
            std::cerr.flush();
        }

        Coefs local_coefs = SplitData(coefs, net_params);
        NetParams local_params = GetLocalParams(net_params);

        if (rank_ == 0) {
            std::cerr << "Starting solution" << std::endl;
            std::cerr.flush();
        }

        Solution local_solution = LocalSolve(net_params, local_params, local_coefs, solver_params);

        MPI_Barrier(MPI_COMM_WORLD);

        return GatherSolutions(local_solution, net_params);
    }

private:
    Solution LocalSolve(const NetParams& global_params, const NetParams& local_params,
                        const Coefs& local_coefs, const SolverParams& solver_params) const {

        const Dimensions& net_size = local_params.net_size;
        const Dimensions& global_net_size = global_params.net_size;

        const int kMaxIters = (global_net_size.M - 1) * (global_net_size.N - 1);
        Matrix w(net_size);  // w_0 = 0
        State state(net_size);

        state.r = local_coefs.F;

        state.inv_op = Solver::GetInvOperatorMatrix(local_params, local_coefs);

        Solver::ApplyOperator(state.inv_op, state.r, &state.z);

        state.p = state.z;

        StorageType rz_local = Dot(state.r, state.z);
        StorageType rz_global = 0.0;
        MPI_Allreduce(&rz_local, &rz_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        state.dot_z_r = rz_global;

        for (int iter = 0; iter < kMaxIters; ++iter) {
            StorageType diff_sq_local = Step(local_params, local_coefs, &state, &w, local_solver_);

            StorageType diff_sq_global = 0.0;
            MPI_Allreduce(&diff_sq_local, &diff_sq_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            const auto delta = solver_params.delta;
            if (diff_sq_global < delta * delta) {
                if (rank_ == 0) {
                    std::cerr << "Converged after " << iter + 1 << " iterations" << std::endl;
                }
                return Solution{w};
            }
        }

        if (rank_ == 0) {
            std::cerr << "Reached maximum number of iterations: " << kMaxIters << std::endl;
        }
        return Solution{w};
    }

    StorageType Step(const NetParams& local_params, const Coefs& local_coefs, State* state,
                     Matrix* w, const PlainSolver&) const {

        auto& r = state->r;
        auto& p = state->p;
        auto& Ap = state->Ap;
        auto& z = state->z;
        auto& dot_z_r = state->dot_z_r;
        auto& inv_op = state->inv_op;

        ExchangeHalos(&p);

        Solver::ApplyDiffOperator(local_params, local_coefs, p, &Ap);

        StorageType pAp_local = Dot(Ap, p);
        StorageType pAp_global = 0.0;
        MPI_Allreduce(&pAp_local, &pAp_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        StorageType alpha = dot_z_r / pAp_global;
        state->alpha = alpha;

        const Dimensions full_size = w->GetActualSize();
        StorageType diff_sq_local = 0.0;

        for (int j = 0; j < full_size.N; ++j) {
            for (int i = 0; i < full_size.M; ++i) {
                StorageType step = alpha * p.Get(i, j);
                diff_sq_local += step * step;
                w->Set(i, j, w->Get(i, j) + step);
            }
        }

        MatApply(&r, Ap,
                 [alpha](StorageType first, StorageType second) { return first - alpha * second; });
        Solver::ApplyOperator(inv_op, r, &z);

        StorageType rz_local = Dot(r, z);
        StorageType rz_global = 0.0;
        MPI_Allreduce(&rz_local, &rz_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        StorageType beta = rz_global / dot_z_r;
        dot_z_r = rz_global;

        MatApply(&p, z,
                 [beta](StorageType first, StorageType second) { return beta * first + second; });

        return diff_sq_local;
    }

    StorageType Step(const NetParams& local_params, const Coefs& local_coefs, State* state,
                     Matrix* w, const OMPSolver&) const {

        auto& r = state->r;
        auto& p = state->p;
        auto& Ap = state->Ap;
        auto& z = state->z;
        auto& dot_z_r = state->dot_z_r;
        auto& inv_op = state->inv_op;

        ExchangeHalos(&p);

        Solver::ApplyDiffOperator(local_params, local_coefs, p, &Ap);

        StorageType pAp_local = DotParallel(Ap, p);
        StorageType pAp_global = 0.0;
        MPI_Allreduce(&pAp_local, &pAp_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        StorageType alpha = dot_z_r / pAp_global;
        state->alpha = alpha;

        const Dimensions full_size = w->GetActualSize();
        StorageType diff_sq_local = 0.0;

#pragma omp parallel for collapse(2) schedule(static) reduction(+ : diff_sq_local)
        for (int j = 0; j < full_size.N; ++j) {
            for (int i = 0; i < full_size.M; ++i) {
                StorageType step = alpha * p.Get(i, j);
                diff_sq_local += step * step;
                w->Set(i, j, w->Get(i, j) + step);
            }
        }

        MatApplyParallel(&r, Ap, [alpha](StorageType first, StorageType second) {
            return first - alpha * second;
        });
        Solver::ApplyOperator(inv_op, r, &z);

        StorageType rz_local = DotParallel(r, z);
        StorageType rz_global = 0.0;
        MPI_Allreduce(&rz_local, &rz_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        StorageType beta = rz_global / dot_z_r;
        dot_z_r = rz_global;

        MatApplyParallel(
            &p, z, [beta](StorageType first, StorageType second) { return beta * first + second; });

        return diff_sq_local;
    }

    void ExchangeHalos(Matrix* m) const {
        const Dimensions full_size = m->GetActualSize();
        const int M = full_size.M;
        const int N = full_size.N;
        const int first_inner = 1;
        const int last_inner = N - 2;
        const int top_halo = 0;
        const int bot_halo = N - 1;
        const int tag = 42;

        std::vector<StorageType> send_up(M), send_down(M);
        std::vector<StorageType> recv_up(M), recv_down(M);

        MPI_Request reqs[4];
        int req_count = 0;

        if (rank_ > 0) {

            for (int i = 0; i < M; ++i) {
                send_up[i] = m->Get(i, first_inner);
            }
            MPI_Isend(send_up.data(), M, MPI_DOUBLE, rank_ - 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);

            MPI_Irecv(recv_up.data(), M, MPI_DOUBLE, rank_ - 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);
        }

        if (rank_ < num_procs_ - 1) {

            for (int i = 0; i < M; ++i) {
                send_down[i] = m->Get(i, last_inner);
            }
            MPI_Isend(send_down.data(), M, MPI_DOUBLE, rank_ + 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);

            MPI_Irecv(recv_down.data(), M, MPI_DOUBLE, rank_ + 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);
        }

        MPI_Waitall(req_count, reqs, MPI_STATUSES_IGNORE);

        if (rank_ > 0) {
            for (int i = 0; i < M; ++i) {
                m->Set(i, top_halo, recv_up[i]);
            }
        }
        if (rank_ < num_procs_ - 1) {
            for (int i = 0; i < M; ++i) {
                m->Set(i, bot_halo, recv_down[i]);
            }
        }
    }

    Solution GatherSolutions(const Solution& local_solution, const NetParams& global_params) const {
        const Dimensions& g_net = global_params.net_size;
        const int M = g_net.M;
        const int N = g_net.N;

        std::vector<int> recv_counts(num_procs_);
        std::vector<int> displs(num_procs_);

        int total_count = 0;
        if (rank_ == 0) {
            for (int r = 0; r < num_procs_; ++r) {
                int n_int, js, je;
                ComputePartition(N, r, num_procs_, n_int, js, je);
                int rows_with_halo = (n_int > 0 ? n_int + 2 : 0);
                int count = (M + 1) * rows_with_halo;
                recv_counts[r] = count;
                displs[r] = total_count;
                total_count += count;
            }
        }

        int n_int_loc, js_loc, je_loc;
        ComputePartition(N, rank_, num_procs_, n_int_loc, js_loc, je_loc);
        int send_rows = (n_int_loc > 0 ? n_int_loc + 2 : 0);
        int send_count = (M + 1) * send_rows;

        std::vector<StorageType> all_data;
        StorageType* recvbuf = nullptr;
        if (rank_ == 0) {
            all_data.resize(total_count);
            recvbuf = all_data.data();
        }

        MPI_Gatherv(local_solution.w.data(), send_count, MPI_DOUBLE, recvbuf, recv_counts.data(),
                    displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        Matrix global_w(g_net);

        if (rank_ == 0) {

            for (int r = 0; r < num_procs_; ++r) {
                int n_int, js, je;
                ComputePartition(N, r, num_procs_, n_int, js, je);
                if (n_int == 0)
                    continue;

                int rows_with_halo = n_int + 2;
                StorageType* block = all_data.data() + displs[r];

                for (int j_loc = 0; j_loc < rows_with_halo; ++j_loc) {
                    int j_glob = (js - 1) + j_loc;
                    if (j_glob < 0 || j_glob > N)
                        continue;

                    for (int i = 0; i <= M; ++i) {
                        StorageType val = block[j_loc * (M + 1) + i];
                        global_w.Set(i, j_glob, val);
                    }
                }
            }
        }

        return Solution{global_w};
    }

    Coefs SplitData(const Coefs& coefs, const NetParams& net_params) const {
        const Dimensions& g_net = net_params.net_size;
        const int M = g_net.M;
        const int N = g_net.N;

        int n_int_loc, js_loc, je_loc;
        ComputePartition(N, rank_, num_procs_, n_int_loc, js_loc, je_loc);

        Dimensions local_net_size{M, n_int_loc + 1};
        Coefs local_coefs(local_net_size);
        const Dimensions local_full_size = local_coefs.A.GetActualSize();

        int recv_rows = (n_int_loc > 0 ? n_int_loc + 2 : 0);
        int recv_count = (M + 1) * recv_rows;

        std::vector<int> send_counts(num_procs_), displs(num_procs_);

        if (rank_ == 0) {
            int total = 0;
            for (int r = 0; r < num_procs_; ++r) {
                int n_int, js, je;
                ComputePartition(N, r, num_procs_, n_int, js, je);
                int rows_with_halo = (n_int > 0 ? n_int + 2 : 0);
                send_counts[r] = (M + 1) * rows_with_halo;

                int row_start = (n_int > 0 ? (js - 1) : 0);
                displs[r] = row_start * (M + 1);
                total += send_counts[r];
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        MPI_Scatterv(coefs.A.data(), send_counts.data(), displs.data(), MPI_DOUBLE,
                     local_coefs.A.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(coefs.B.data(), send_counts.data(), displs.data(), MPI_DOUBLE,
                     local_coefs.B.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(coefs.F.data(), send_counts.data(), displs.data(), MPI_DOUBLE,
                     local_coefs.F.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        std::cerr << "[rank=" << rank_ << "] Got coefs with " << local_full_size.N
                  << " rows (incl. halos)" << std::endl;

        return local_coefs;
    }

    NetParams GetLocalParams(const NetParams& net_params) const {
        NetParams local_params{net_params};

        int n_int_loc, js_loc, je_loc;
        ComputePartition(net_params.net_size.N, rank_, num_procs_, n_int_loc, js_loc, je_loc);

        local_params.net_size = {net_params.net_size.M, n_int_loc + 1};

        return local_params;
    }

private:
    Solver local_solver_;
    int rank_{0};
    int num_procs_{1};
};
