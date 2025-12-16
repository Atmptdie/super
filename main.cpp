#include <vector>
#include <cmath>
#include <iostream>
#include <string>

#include <cuda_runtime.h>

#include <initial.h>
#include <data.h>
// #include <solver.h>
#include <solvers/kernels.cuh>

// void PrintSep() {
//     std::cerr << "-------------------\n\n";
// }

// void SaveSolutionCSV(const std::string& path, const Solution& solution,
//                      const NetParams& net_params) {
//     std::ofstream out(path);

//     out << "x,y,value\n";
//     const auto& step = net_params.step;
//     const auto& start = net_params.border.left_low;
//     const auto& size = net_params.net_size;

//     for (int i = 0; i <= size.M; ++i) {
//         for (int j = 0; j <= size.N; ++j) {
//             Point current{start.x + step.x * i, start.y + step.y * j};
//             out << current.x << "," << current.y << "," << solution.w.Get(i, j) << '\n';
//         }
//     }
// }

// template <class Solver>
// StorageType MeasureDiff(const NetParams& net_params, const Coefs& coefs, const Solver& solver,
//                         const Solution& solution) {
//     StorageType diff = 0.0;

//     const auto& w = solution.w;
//     const auto& F = coefs.F;
//     const auto& size = net_params.net_size;
//     Matrix Aw(size);

//     solver.ApplyDiffOperator(net_params, coefs, w, &Aw);

//     MatApply(&Aw, F, [&diff](StorageType first, StorageType second) {
//         StorageType value = first - second;

//         diff += value * value;
//         return first;
//     });

//     return diff;
// }

// template <class Solver>
// StorageType MeasureDiff(const NetParams& net_params, const Coefs& coefs, const MPISolver<Solver>&,
//                         const Solution& solution) {
//     StorageType diff = 0.0;

//     const auto& w = solution.w;
//     const auto& F = coefs.F;
//     const auto& size = net_params.net_size;
//     Matrix Aw(size);

//     Solver::ApplyDiffOperator(net_params, coefs, w, &Aw);

//     MatApply(&Aw, F, [&diff](StorageType first, StorageType second) {
//         StorageType value = first - second;

//         diff += value * value;
//         return first;
//     });

//     return diff;
// }

// template <class Solver>
// void RunSingleTest(const Solver& solver, const SolverParams& solver_params,
//                    const NetParams& net_params, const Coefs& coefs, bool save_solution = false) {
//     const auto& size = net_params.net_size;
//     std::cerr << "Starting Test[" << "M=" << size.M << ", N=" << size.N << "]" << std::endl;
//     double start = omp_get_wtime();
//     auto solution = solver.Solve(net_params, coefs, solver_params);
//     std::cerr << "time: " << omp_get_wtime() - start << std::endl;

//     StorageType diff = MeasureDiff(net_params, coefs, solver, solution);
//     std::cerr << "diff: " << sqrt(diff) << " " << sqrt(diff) / (size.M * size.N) << std::endl;
//     if (save_solution) {
//         const std::string path = "./sol.csv";
//         std::cerr << "saving solution to " << path << '\n';
//         SaveSolutionCSV(path, solution, net_params);
//     }
//     solution.w.Print();
//     PrintSep();
// }

// template <class LocalSolver>
// void RunSingleTestMPI(const MPISolver<LocalSolver>& solver, const SolverParams& solver_params,
//                       const NetParams& net_params, const Coefs& coefs, int rank,
//                       bool save_solution = false) {
//     const auto& size = net_params.net_size;
//     if (!rank) {
//         std::cerr << "Starting Test[" << "M=" << size.M << ", N=" << size.N << "]" << std::endl;
//     }
//     double start = MPI_Wtime();
//     auto solution = solver.Solve(net_params, coefs, solver_params);
//     double end = MPI_Wtime();

//     MPI_Barrier(MPI_COMM_WORLD);

//     if (!rank) {
//         std::cerr << "time: " << end - start << std::endl;
//         StorageType diff = MeasureDiff(net_params, coefs, solver, solution);
//         std::cerr << "diff: " << sqrt(diff) << " " << sqrt(diff) / (size.M * size.N) << std::endl;
//         if (save_solution) {
//             const std::string path = "./sol.csv";
//             std::cerr << "saving solution to " << path << '\n';
//             SaveSolutionCSV(path, solution, net_params);
//         }

//         PrintSep();
//     }
// }

// void RunTests() {
//     const Triangle area{{3, 0}, {0, 2}, {-3, 0}};
//     const Rectangle border{{-3, 0}, {3, 2}};
//     SolverParams solver_params{1e-10};
//     {
//         constexpr int M = 16, N = 24;
//         NetParams net_params(area, border, Dimensions{M, N});

//         std::cerr << "Running tests for " << "M=" << M << ", N=" << N << "\n";
//         std::cerr << "Getting coefficients" << std::endl;
//         auto coefs = GetCoefs(net_params);

//         {
//             PlainSolver solver;
//             RunSingleTest(solver, solver_params, net_params, coefs);
//         }

//         // for (int num_threads = 1; num_threads <= 8; num_threads <<= 1) {
//         //     OMPSolver solver(num_threads);
//         //     RunSingleTest(solver, solver_params, net_params, coefs);
//         // }
//     }

//     // {
//     //     constexpr int M = 800, N = 1200;
//     //     NetParams net_params(area, border);

//     //     std::cerr << "Running tests for " << "M=" << M << ", N=" << N << "\n";
//     //     std::cerr << "Getting coefficients" << std::endl;
//     //     auto coefs = GetCoefs(net_params);

//     //     {
//     //         PlainSolver solver;
//     //         RunSingleTest(solver, solver_params, net_params, coefs);
//     //     }

//     //     for (int num_threads = 1; num_threads <= 32; num_threads <<= 1) {
//     //         OMPSolver solver(num_threads);
//     //         RunSingleTest(solver, solver_params, net_params, coefs);
//     //     }
//     // }
// }

// void RunTestsMPIPlain() {
//     int rank;
//     MPI_Comm_rank(MPI_COMM_WORLD, &rank);

//     const Triangle area{{3, 0}, {0, 2}, {-3, 0}};
//     const Rectangle border{{-3, 0}, {3, 2}};
//     SolverParams solver_params{1e-10};
//     {
//         constexpr int M = 800, N = 1200;
//         NetParams net_params(area, border, Dimensions{M, N});

//         if (!rank) {
//             std::cerr << "Running tests for " << "M=" << M << ", N=" << N << "\n";
//             std::cerr << "Getting coefficients" << std::endl;
//         }
//         Coefs coefs(0, 0);

//         if (!rank) {
//             coefs.Init(GetCoefs(net_params));
//         }

//         MPISolver<PlainSolver> solver;
//         RunSingleTestMPI(solver, solver_params, net_params, coefs, rank);
//     }
//     // {
//     //     constexpr int M = 800, N = 1200;
//     //     NetParams net_params(area, border, Dimensions{M, N});

//     //     if (!rank) {
//     //         std::cerr << "Running tests for " << "M=" << M << ", N=" << N << "\n";
//     //         std::cerr << "Getting coefficients" << std::endl;
//     //     }
//     //     Coefs coefs(0, 0);

//     //     if (!rank) {
//     //         coefs.Init(GetCoefs(net_params));
//     //     }

//     //     MPISolver<PlainSolver> solver;
//     //     RunSingleTestMPI(solver, solver_params, net_params, coefs, rank);
//     // }
// }

// void RunTestsMPIOMP() {
//     int rank;
//     MPI_Comm_rank(MPI_COMM_WORLD, &rank);

//     const Triangle area{{3, 0}, {0, 2}, {-3, 0}};
//     const Rectangle border{{-3, 0}, {3, 2}};
//     SolverParams solver_params{1e-10};
//     // {
//     //     constexpr int M = 400, N = 600;
//     //     NetParams net_params(area, border, Dimensions{M, N});

//     //     if (!rank) {
//     //         std::cerr << "Running tests for " << "M=" << M << ", N=" << N << "\n";
//     //         std::cerr << "Getting coefficients" << std::endl;
//     //     }
//     //     Coefs coefs(0, 0);

//     //     if (!rank) {
//     //         coefs.Init(GetCoefs(net_params));
//     //     }

//     //     MPISolver<PlainSolver> solver;
//     //     RunSingleTestMPI(solver, solver_params, net_params, coefs, rank);
//     // }
//     {
//         constexpr int M = 800, N = 1200;
//         NetParams net_params(area, border, Dimensions{M, N});

//         if (!rank) {
//             std::cerr << "Running tests for " << "M=" << M << ", N=" << N << "\n";
//             std::cerr << "Getting coefficients" << std::endl;
//         }
//         Coefs coefs(0, 0);

//         if (!rank) {
//             coefs.Init(GetCoefs(net_params));
//         }

//         MPISolver<OMPSolver> solver(-1);
//         RunSingleTestMPI(solver, solver_params, net_params, coefs, rank);
//         MPI_Barrier(MPI_COMM_WORLD);
//     }
//     // {
//     //     constexpr int M = 800, N = 1200;
//     //     NetParams net_params(area, border, Dimensions{M, N});

//     //     if (!rank) {
//     //         std::cerr << "Running tests for " << "M=" << M << ", N=" << N << "\n";
//     //         std::cerr << "Getting coefficients" << std::endl;
//     //     }
//     //     Coefs coefs(0, 0);

//     //     if (!rank) {
//     //         coefs.Init(GetCoefs(net_params));
//     //     }

//     //     MPISolver<PlainSolver> solver;
//     //     RunSingleTestMPI(solver, solver_params, net_params, coefs, rank);
//     //     MPI_Barrier(MPI_COMM_WORLD);
//     // }
// }

// int main(int argc, char* argv[]) {
// #ifndef TESTMPI
//     RunTests();

//     return 0;
// #endif

//     MPI_Init(&argc, &argv);

// #ifdef MPIPLAIN
//     RunTestsMPIPlain();
// #endif

// #ifdef MPIOMP
//     RunTestsMPIOMP();
// #endif

//     MPI_Finalize();
//     return 0;
// }


int main() {
    
}