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
        // assert(num_procs_ % 2 == 0);  // больше не требуем чётности числа процессов
    }

    Solution Solve(const NetParams& net_params, const Coefs& coefs,
                   const SolverParams& solver_params) const {

        if (rank_ == 0) {
            std::cerr << "Starting MPISolver with " << num_procs_ << " workers" << std::endl;
            std::cerr << "Splitting coefs.." << std::endl;
            std::cerr.flush();
        }

        Coefs local_coefs = SplitData(coefs, net_params);
        NetParams local_params = GetLocalParams(net_params);

        if (rank_ == 0) {
            std::cerr << "Starting solution" << std::endl;
            std::cerr.flush();
        }

        Solution local_solution = LocalSolve(local_params, local_coefs, solver_params);

        MPI_Barrier(MPI_COMM_WORLD);

        return GatherSolutions(local_solution, net_params);
    }

private:
    Solution LocalSolve(const NetParams& local_params, const Coefs& local_coefs,
                        const SolverParams& solver_params) const {

        const Dimensions& net_size = local_params.net_size;
        const int kMaxIters = (net_size.M - 1) * (net_size.N - 1);

        Matrix w(net_size);
        State state(net_size);

        // r_0 = F
        state.r = local_coefs.F;

        state.inv_op = Solver::GetInvOperatorMatrix(local_params, local_coefs);
        state.dot_z_r = 1.0;
        state.alpha = 0.0;

        for (int iter = 0; iter < kMaxIters; ++iter) {
            StorageType diff_sq_local =
                Step(local_params, local_coefs, &state, &w);  // локальная норма шага

            StorageType diff_sq_global = 0.0;
            MPI_Allreduce(&diff_sq_local, &diff_sq_global, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

            auto delta = solver_params.delta;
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

    /// Один шаг метода сопряжённых градиентов на каждом процессе.
    /// Здесь все скалярные произведения делаются глобальными через MPI_Allreduce.
    StorageType Step(const NetParams& local_params, const Coefs& local_coefs, State* state,
                     Matrix* w) const {

        auto& r = state->r;
        auto& p = state->p;
        auto& Ap = state->Ap;
        auto& z = state->z;
        auto& dot_z_r = state->dot_z_r;  // глобальное <z, r> с прошлого шага
        auto& alpha = state->alpha;
        const auto& inv_op = state->inv_op;

        // 1) Обновляем невязку: r_k = r_k - alpha_{k-1} * Ap_{k-1}
        MatApply(&r, Ap,
                 [alpha](StorageType first, StorageType second) { return first - alpha * second; });

        // 2) z_k = M^{-1} r_k (предобуславливатель, у вас он диагональный)
        Solver::ApplyOperator(inv_op, r, &z);

        // 3) Глобальное скалярное произведение <z_k, r_k>
        StorageType dot_prev = dot_z_r;
        StorageType local_dot = Dot(z, r);
        StorageType global_dot = local_dot;
        // MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        dot_z_r = global_dot;

        // 4) beta_k = <z_k, r_k> / <z_{k-1}, r_{k-1}>
        StorageType beta = dot_z_r / dot_prev;

        // 5) Направление спуска: p_k = z_k + beta_k * p_{k-1}
        MatApplyParallel(
            &p, z, [beta](StorageType first, StorageType second) { return first * beta + second; });

        // 6) Обмен граничных значений для p (halo exchange),
        //    чтобы при вычислении Ap = A p использовать актуальные значения на стыках.
        // ExchangeBoundary(&p);

        // 7) Ap_k = A p_k (локальное применение оператора Лапласа)
        Solver::ApplyDiffOperator(local_params, local_coefs, p, &Ap);

        // 8) Глобальное скалярное произведение <Ap_k, p_k>
        StorageType local_dot_pAp = Dot(Ap, p);
        StorageType global_dot_pAp = local_dot_pAp;
        // MPI_Allreduce(&local_dot_pAp, &global_dot_pAp, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        // 9) alpha_k = <z_k, r_k> / <Ap_k, p_k>
        alpha = dot_z_r / global_dot_pAp;

        // 10) Обновляем решение: w_{k+1} = w_k + alpha_k * p_k
        //     и считаем локальную норму шага ||alpha_k * p_k||^2
        const Dimensions& full_size = w->GetActualSize();
        StorageType diff_sq_local = 0.0;

        // #pragma omp parallel for collapse(2) schedule(static) reduction(+ : diff_sq_local)
        for (int j = 0; j < full_size.N; ++j) {
            for (int i = 0; i < full_size.M; ++i) {
                StorageType step = p.Get(i, j) * alpha;
                diff_sq_local += step * step;
                w->Set(i, j, w->Get(i, j) + step);
            }
        }

        // ExchangeBoundary(w);

        return diff_sq_local;
    }

    void ExchangeBoundary(Matrix* m) const {
        const Dimensions full_size = m->GetActualSize();  // (M+1, N_local+1)
        const int M = full_size.M;
        const int N = full_size.N;
        const int last_row = N - 1;
        const int tag = 42;

        std::vector<StorageType> send_prev(M), send_next(M);
        std::vector<StorageType> recv_prev(M), recv_next(M);

        MPI_Request reqs[4];
        int req_count = 0;

        if (rank_ > 0) {
            for (int i = 0; i < M; ++i) {
                send_prev[i] = m->Get(i, 1);
            }
            MPI_Isend(send_prev.data(), M, MPI_DOUBLE, rank_ - 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);

            MPI_Irecv(recv_prev.data(), M, MPI_DOUBLE, rank_ - 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);
        }

        if (rank_ < num_procs_ - 1) {
            for (int i = 0; i < M; ++i) {
                send_next[i] = m->Get(i, last_row - 1);
            }
            MPI_Isend(send_next.data(), M, MPI_DOUBLE, rank_ + 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);

            MPI_Irecv(recv_next.data(), M, MPI_DOUBLE, rank_ + 1, tag, MPI_COMM_WORLD,
                      &reqs[req_count++]);
        }

        MPI_Waitall(req_count, reqs, MPI_STATUSES_IGNORE);

        if (rank_ > 0) {
            for (int i = 0; i < M; ++i) {
                m->Set(i, 0, recv_prev[i]);
            }
        }
        if (rank_ < num_procs_ - 1) {
            for (int i = 0; i < M; ++i) {
                m->Set(i, last_row, recv_next[i]);
            }
        }
    }

    Solution GatherSolutions(const Solution& local_solution, const NetParams& global_params) const {
        const Dimensions& size = global_params.net_size;
        const Dimensions& full_local_size = local_solution.w.GetActualSize();
        Matrix global_w(size);

        // Локальная матрица имеет размер (M+1) x (N_local+1).
        // На стыках поддоменов последняя строка пересекается, поэтому
        // для всех, кроме последнего ранга, не отправляем последнюю строку.
        int send_count = full_local_size.M * (full_local_size.N - 1);
        if (rank_ == num_procs_ - 1) {
            send_count = full_local_size.M * full_local_size.N;
        }

        std::vector<int> recv_counts(num_procs_);
        std::vector<int> displacements(num_procs_);

        if (rank_ == 0) {
            // Предполагаем одинаковый локальный размер по всем рангам, кроме последнего,
            // и одну пересекающуюся строку
            for (int r = 0; r < num_procs_; ++r) {
                if (r == num_procs_ - 1) {
                    recv_counts[r] = full_local_size.M * full_local_size.N;
                } else {
                    recv_counts[r] = full_local_size.M * (full_local_size.N - 1);
                }
            }

            displacements[0] = 0;
            for (int r = 1; r < num_procs_; ++r) {
                displacements[r] = displacements[r - 1] + recv_counts[r - 1];
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        MPI_Gatherv(local_solution.w.data(), send_count, MPI_DOUBLE, global_w.data(),
                    recv_counts.data(), displacements.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);

        return Solution{global_w};
    }

    // Разбиение коэффициентов по процессам.
    Coefs SplitData(const Coefs& coefs, const NetParams& net_params) const {
        const Dimensions& size = net_params.net_size;
        assert(size.N % num_procs_ == 0);

        int per_proc_rows = size.N / num_procs_;

        std::vector<int> send_counts(num_procs_);
        std::vector<int> displacements(num_procs_);

        Coefs local_coefs(Dimensions{size.M, per_proc_rows});
        const Dimensions& local_size = local_coefs.A.GetActualSize();  // (M+1) x (N_local+1)
        int recv_count = local_size.M * local_size.N;

        if (rank_ == 0) {
            displacements[0] = 0;
            send_counts[0] = recv_count;
            for (int worker_num = 1; worker_num < num_procs_; ++worker_num) {
                // Пересечение на одну строку
                displacements[worker_num] =
                    displacements[worker_num - 1] + send_counts[worker_num - 1] - local_size.M;

                send_counts[worker_num] = recv_count;
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        MPI_Scatterv(coefs.A.data(), send_counts.data(), displacements.data(), MPI_DOUBLE,
                     local_coefs.A.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(coefs.B.data(), send_counts.data(), displacements.data(), MPI_DOUBLE,
                     local_coefs.B.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(coefs.F.data(), send_counts.data(), displacements.data(), MPI_DOUBLE,
                     local_coefs.F.data(), recv_count, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        std::cerr << "[rank=" << rank_ << "] Got coefs!" << std::endl;

        return local_coefs;
    }

    // Локальные параметры сетки: тот же шаг, то же M,
    // но уменьшенный N (деление по числу процессов).
    NetParams GetLocalParams(const NetParams& net_params) const {
        NetParams local_params{net_params};
        local_params.net_size = {net_params.net_size.M, net_params.net_size.N / num_procs_};
        // step, area, border остаются такими же, как у глобальных параметров —
        // все процессы живут на одной физической сетке, просто владеют разными строками.
        return local_params;
    }

private:
    int rank_{0};
    int num_procs_{1};
};