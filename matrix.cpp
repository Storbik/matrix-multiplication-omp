#include <iostream>
#include <cstdlib>
#include <iomanip>
#include <omp.h>
#include <cstring>

using namespace std;

void generate_matrix(int ***matrix, int rows, int cols) {
    *matrix = new int *[rows];
    for (int i = 0; i < rows; ++i) {
        (*matrix)[i] = new int[cols];
        for (int j = 0; j < cols; ++j)
            (*matrix)[i][j] = rand() % 100;
    }
}

void free_matrix(int ***matrix, int rows) {
    if (*matrix) {
        for (int i = 0; i < rows; ++i)
            delete[] (*matrix)[i];
        delete[] *matrix;
        *matrix = nullptr;
    }
}

void matrix_multiply_sequential(int **A, int **B, int **C, int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < K; ++j) {
            C[i][j] = 0;
            for (int t = 0; t < N; ++t) {
                C[i][j] += A[i][t] * B[t][j];
            }
        }
    }
}

void matrix_multiply_parallel(int **A, int **B, int **C, int M, int N, int K, int P) {
    omp_set_num_threads(P);
    #pragma omp parallel for shared(A, B, C) collapse(2)
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < K; ++j) {
            C[i][j] = 0;
            for (int t = 0; t < N; ++t) {
                C[i][j] += A[i][t] * B[t][j];
            }
        }
    }
}

int main(int argc, char *argv[]) {
    int M = atoi(argv[1]);
    int N = atoi(argv[2]);
    int K = atoi(argv[3]);
    int P = atoi(argv[4]);

    srand(42);


    int **A, **B, **C;
    generate_matrix(&A, M, N);
    generate_matrix(&B, N, K);
    
    C = new int *[M];
    for (int i = 0; i < M; ++i)
        C[i] = new int[K];

    double execution_time = 0.0;

    if (P == 1) {
        double start_time = omp_get_wtime();
        matrix_multiply_sequential(A, B, C, M, N, K);
        double end_time = omp_get_wtime();
        execution_time = end_time - start_time;
    } else {
        double start_time = omp_get_wtime();
        matrix_multiply_parallel(A, B, C, M, N, K, P);
        double end_time = omp_get_wtime();
        execution_time = end_time- start_time;
    }

    cout << fixed << setprecision(6) << execution_time << endl;

    free_matrix(&A, M);
    free_matrix(&B, N);
    free_matrix(&C, M);

    return 0;
}