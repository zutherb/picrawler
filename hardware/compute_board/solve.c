// Conjugate gradients on a net of conductances between neighbouring cells (6-neighbour grid, any number of layers).
// cc -O3 -ffast-math -shared -fPIC -o solve.so solve.c    (simulate_layout.py does this itself)
#include <math.h>
#include <stdlib.h>

// link: up to n*6 neighbours (index or -1) and their conductances g; diag: sum of g plus losses to the outside.
int solve(long n, const int *link, const double *g, const double *diag, const double *load, double *x, double tol, int limit) {
    double *r = malloc(4 * n * sizeof(double)), *z = r + n, *p = z + n, *q = p + n, rz = 0, first = 0;
    int it = 0;
    for (long i = 0; i < n; i++) {
        double s = diag[i] * x[i];
        for (int k = 0; k < 6; k++) { int j = link[6 * i + k]; if (j >= 0) s -= g[6 * i + k] * x[j]; }
        r[i] = load[i] - s;
        first += fabs(load[i]);
        z[i] = p[i] = r[i] / diag[i];
        rz += r[i] * z[i];
    }
    if (first == 0) limit = 0;
    for (; it < limit; it++) {
        double pq = 0, next = 0, worst = 0;
        for (long i = 0; i < n; i++) {
            double s = diag[i] * p[i];
            const int *l = link + 6 * i;
            const double *c = g + 6 * i;
            for (int k = 0; k < 6; k++) if (l[k] >= 0) s -= c[k] * p[l[k]];
            q[i] = s;
            pq += p[i] * s;
        }
        double a = rz / pq;
        for (long i = 0; i < n; i++) {
            x[i] += a * p[i];
            r[i] -= a * q[i];
            double e = fabs(r[i]);
            if (e > worst) worst = e;
            next += r[i] * r[i] / diag[i];
        }
        if (worst < tol * first) break;
        double b = next / rz;
        rz = next;
        for (long i = 0; i < n; i++) p[i] = r[i] / diag[i] + b * p[i];
    }
    free(r);
    return it;
}

// Marks everything that is connected with the cells already marked 1.
void reach(long n, const int *link, unsigned char *mark) {
    int *stack = malloc(n * sizeof(int));
    long top = 0;
    for (long i = 0; i < n; i++) if (mark[i]) stack[top++] = (int)i;
    while (top) {
        int i = stack[--top];
        for (int k = 0; k < 6; k++) { int j = link[6L * i + k]; if (j >= 0 && !mark[j]) { mark[j] = 1; stack[top++] = j; } }
    }
    free(stack);
}
