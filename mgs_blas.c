#include <stdio.h>
#include <stdlib.h>
#include <complex.h>
#include <math.h>
#ifdef __APPLE__
  #include <Accelerate/Accelerate.h>
  static inline double complex zdotc_compat(const int n,
                                           const void *x, const int incx,
                                           const void *y, const int incy) {
      double complex out;
      cblas_zdotc_sub(n, x, incx, y, incy, &out);
      return out;
  }
#else
  #include <cblas.h>
  // OpenBLAS/CBLAS on Linux often has cblas_zdotc returning a value; if not, we can switch to *_sub later.
  static inline double complex zdotc_compat(const int n,
                                           const void *x, const int incx,
                                           const void *y, const int incy) {
      return cblas_zdotc(n, x, incx, y, incy);
  }
#endif

// --- macOS Accelerate compatibility: use cblas_zdotc_sub ---
static inline double complex zdotc_compat(const int n,
                                         const void *x, const int incx,
                                         const void *y, const int incy) {
    double complex out;
    cblas_zdotc_sub(n, x, incx, y, incy, &out);
    return out;
}

#define DIM 200
#define N 10   

static double urand01(void) {
    return (double)rand() / (double)RAND_MAX;
}

int main(void) {
    int i, j;

   
    double complex v[N][DIM];
    double complex u[N][DIM];

    srand(0);
    for (i = 0; i < N; i++) {
        for (int k = 0; k < DIM; k++) {
            double re = urand01();
            double im = urand01();
            v[i][k] = re + im * I;
        }
    }

    // 2) Modified Gram-Schmidt :contentReference[oaicite:2]{index=2}
    for (i = 0; i < N; i++) {
        // α = ||v_i||2   
        double alpha = cblas_dznrm2(DIM, v[i], 1);

        // u_i = v_i / α
        
        for (int k = 0; k < DIM; k++) u[i][k] = v[i][k];

        //  BLAS: u_i *= (1/alpha)
        double complex inv_alpha = 1.0 / alpha;
        cblas_zscal(DIM, &inv_alpha, u[i], 1);

        // for j = i+1..N: v_j = v_j - (u_i^† v_j) u_i
        for (j = i + 1; j < N; j++) {
            // β = u_i^† v_j  (共轭内积)
            double complex beta = zdotc_compat(DIM, u[i], 1, v[j], 1);


            // v_j = v_j - β u_i  => v_j += (-beta) * u_i
            double complex minus_beta = -beta;
            cblas_zaxpy(DIM, &minus_beta, u[i], 1, v[j], 1);
        }
    }

    // 3) ||u_i|| equal 1 :contentReference[oaicite:3]{index=3}
    printf("Vector norms (should be ~1):\n");
    for (i = 0; i < N; i++) {
        double norm = cblas_dznrm2(DIM, u[i], 1);
        printf("||u[%d]|| = %.15e\n", i, norm);
    }

    // 4) u_i^† u_j equal or not 0 :contentReference[oaicite:4]{index=4}
    printf("\nInner products (should be ~0 for i!=j):\n");
    for (i = 0; i < N; i++) {
        for (j = i + 1; j < N; j++) {
            double complex ip = zdotc_compat(DIM, u[i], 1, u[j], 1);

            printf("<u[%d],u[%d]> = %.3e + %.3e i\n",
                   i, j, creal(ip), cimag(ip));
        }
    }

    return 0;
}

