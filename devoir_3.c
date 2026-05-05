#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define DLL_EXPORT __declspec(dllexport)
#else
#define DLL_EXPORT
#endif

/* ========================================================================= */
/* VARIABLES GLOBALES POUR COMMUNICATION AVEC PYTHON (CTYPES)                */
/* ========================================================================= */
DLL_EXPORT double c_residual_history[50000];
DLL_EXPORT int c_iterations = 0;

/* ========================================================================= */
/* 1. STRUCTURES DE DONNÉES                                                  */
/* ========================================================================= */

struct CSR {
    int n;          
    int nnz;        
    double *val;    
    int *col_idx;   
    int *row_ptr;   
};

typedef struct {
    int row;
    int col;
    double val;
} triplet;

struct CGParameters {
    int max_iter;   
    double tol;     
    int verb;       
    int n_iter;     
    int res;        
};

/* ========================================================================= */
/* 2. UTILITAIRES ET LECTURE DE FICHIER                                      */
/* ========================================================================= */

int compare_triplets(const void *a, const void *b) {
    const triplet *t1 = (const triplet *)a;
    const triplet *t2 = (const triplet *)b;
    if (t1->row != t2->row) return t1->row - t2->row;
    return t1->col - t2->col;
}

void freeCSR(struct CSR *A) {
    if (A != NULL) {
        if (A->val != NULL) free(A->val);
        if (A->col_idx != NULL) free(A->col_idx);
        if (A->row_ptr != NULL) free(A->row_ptr);
        free(A);
    }
}

struct CSR* read_matrix_market(const char *filename) {
    FILE *f = fopen(filename, "r");
    if (!f) {
        fprintf(stderr, "Erreur : Impossible d'ouvrir le fichier %s\n", filename);
        return NULL;
    }

    char line[4096];
    int is_symmetric = 0;

    if (fgets(line, sizeof(line), f) != NULL) {
        if (strstr(line, "symmetric") != NULL) is_symmetric = 1;
    }

    while (fgets(line, sizeof(line), f) != NULL) {
        if (line[0] != '%') break;
    }

    int n, m, nnz_file;
    if (sscanf(line, "%d %d %d", &n, &m, &nnz_file) != 3) {
        fclose(f);
        return NULL;
    }

    triplet *aaa = (triplet *)malloc(2 * nnz_file * sizeof(triplet));
    if (!aaa) {
        fclose(f);
        return NULL;
    }

    int act_nnz = 0;
    for (int k = 0; k < nnz_file; k++) {
        int i, j;
        double val;
        fscanf(f, "%d %d %lf", &i, &j, &val);

        int r = i - 1;
        int c = j - 1;

        aaa[act_nnz].row = r;
        aaa[act_nnz].col = c;
        aaa[act_nnz].val = val;
        act_nnz++;

        if (is_symmetric && r != c) {
            aaa[act_nnz].row = c;
            aaa[act_nnz].col = r;
            aaa[act_nnz].val = val;
            act_nnz++;
        }
    }
    fclose(f);

    qsort(aaa, act_nnz, sizeof(triplet), compare_triplets);

    struct CSR *A = (struct CSR *)malloc(sizeof(struct CSR));
    if (!A) {
        free(aaa);
        return NULL;
    }

    A->n = n;
    A->nnz = act_nnz;
    A->val = (double *)malloc(A->nnz * sizeof(double));
    A->col_idx = (int *)malloc(A->nnz * sizeof(int));
    A->row_ptr = (int *)malloc((n + 1) * sizeof(int));

    if (!A->val || !A->col_idx || !A->row_ptr) {
        freeCSR(A);
        free(aaa);
        return NULL;
    }

    int current_row = 0;
    A->row_ptr[0] = 0;

    for (int k = 0; k < A->nnz; k++) {
        A->val[k] = aaa[k].val;
        A->col_idx[k] = aaa[k].col;
        while (current_row < aaa[k].row) {
            current_row++;
            A->row_ptr[current_row] = k;
        }
    }

    while (current_row < n) {
        current_row++;
        A->row_ptr[current_row] = A->nnz;
    }

    free(aaa);
    return A;
}

/* ========================================================================= */
/* 3. OPÉRATIONS ALGÈBRE LINÉAIRE                                            */
/* ========================================================================= */

void matXvecCSR(double *x, struct CSR *A, double *Ax) {
    for(int i = 0; i < A->n; i++) {
        double sum = 0;
        int start = A->row_ptr[i];
        int end   = A->row_ptr[i+1]; 
        for(int j = start; j < end; j++) {
            sum += A->val[j] * x[A->col_idx[j]];
        }
        Ax[i] = sum;
    }
}

double dot_product(int n, double *v1, double *v2) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += v1[i] * v2[i];
    return sum;
}

/* ========================================================================= */
/* 4. PRÉCONDITIONNEURS                                                      */
/* ========================================================================= */

double* build_diagonal_precond(struct CSR *A) {
    double *d = (double*)malloc(A->n * sizeof(double));
    for (int i = 0; i < A->n; i++) d[i] = 0.0;
    for (int i = 0; i < A->n; i++) {
        for (int k = A->row_ptr[i]; k < A->row_ptr[i+1]; k++) {
            if (A->col_idx[k] == i) {
                d[i] = A->val[k];
                break;
            }
        }
    }
    return d;
}

int apply_precond_diagonal(int n, double *r, double *z, void *P) {
    double *d = (double*)P;
    for (int i = 0; i < n; i++) z[i] = r[i] / d[i];
    return 0;
}

void* build_ilu0_precond(struct CSR *A) {
    int n = A->n;
    struct CSR *M = (struct CSR *)malloc(sizeof(struct CSR));
    M->n = n;
    M->nnz = A->nnz;
    M->row_ptr = (int *)malloc((n + 1) * sizeof(int));
    M->col_idx = (int *)malloc(M->nnz * sizeof(int));
    M->val = (double *)malloc(M->nnz * sizeof(double));

    for(int i = 0; i <= n; i++) M->row_ptr[i] = A->row_ptr[i];
    for(int i = 0; i < M->nnz; i++) {
        M->col_idx[i] = A->col_idx[i];
        M->val[i] = A->val[i];
    }

    for (int i = 1; i < n; i++) {
        for (int k = M->row_ptr[i]; k < M->row_ptr[i+1]; k++) {
            int j = M->col_idx[k];
            if (j >= i) break; 

            double diag_j = 0.0;
            for (int p = M->row_ptr[j]; p < M->row_ptr[j+1]; p++) {
                if (M->col_idx[p] == j) {
                    diag_j = M->val[p];
                    break;
                }
            }

            M->val[k] = M->val[k] / diag_j; 

            for (int p = k + 1; p < M->row_ptr[i+1]; p++) {
                int m = M->col_idx[p];
                for (int q = M->row_ptr[j]; q < M->row_ptr[j+1]; q++) {
                    if (M->col_idx[q] == m) {
                        M->val[p] -= M->val[k] * M->val[q];
                        break;
                    }
                }
            }
        }
    }
    return (void *)M;
}

int apply_precond_ilu0(int n, double *r, double *z, void *P) {
    struct CSR *M = (struct CSR *)P;
    double *y = (double *)malloc(n * sizeof(double));

    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int k = M->row_ptr[i]; k < M->row_ptr[i+1]; k++) {
            int j = M->col_idx[k];
            if (j < i) sum += M->val[k] * y[j];
            else break;
        }
        y[i] = r[i] - sum;
    }

    for (int i = n - 1; i >= 0; i--) {
        double sum = 0.0;
        double diag = 1.0;
        for (int k = M->row_ptr[i]; k < M->row_ptr[i+1]; k++) {
            int j = M->col_idx[k];
            if (j > i) sum += M->val[k] * z[j];
            else if (j == i) diag = M->val[k];
        }
        z[i] = (y[i] - sum) / diag;
    }

    free(y);
    return 0;
}

/* ========================================================================= */
/* 5. SOLVEURS CG ET PCG                                                     */
/* ========================================================================= */

void CG(struct CSR *A, double *b, double *x, struct CGParameters *p) {
    int n = A->n;
    double *r = (double *)malloc(n * sizeof(double)); 
    double *d = (double *)malloc(n * sizeof(double)); 
    double *Ad = (double *)malloc(n * sizeof(double)); 
    double *Ax = (double *)malloc(n * sizeof(double)); 

    matXvecCSR(x, A, Ax);
    double norm_b = sqrt(dot_product(n, b, b));
    
    if (norm_b == 0) {
        for (int i = 0; i < n; i++) x[i] = 0;
        p->n_iter = 0;
        p->res = 0;
        return;
    }

    for (int i = 0; i < n; i++) {
        r[i] = b[i] - Ax[i];
        d[i] = r[i]; 
    }

    double rr_old = dot_product(n, r, r);
    if (sqrt(rr_old) < p->tol * norm_b) {
        p->n_iter = 0;
        p->res = 0;
        free(r); free(d); free(Ad); free(Ax);
        return;
    }

    p->res = 1; 

    for (int k = 0; k < p->max_iter; k++) {
        p->n_iter = k + 1;
        matXvecCSR(d, A, Ad);
        double dAd = dot_product(n, d, Ad);
        
        if (dAd <= 0) { p->res = 2; break; }
        
        double alpha = rr_old / dAd;
        for (int i = 0; i < n; i++) {
            x[i] = x[i] + alpha * d[i];
            r[i] = r[i] - alpha * Ad[i];
        }

        double rr_new = dot_product(n, r, r);
        
        /* Enregistrement pour Python */
        if (k < 50000) {
            c_residual_history[k] = sqrt(rr_new);
            c_iterations = k + 1;
        }

        if (p->verb > 0) printf("Iter %d: ||r|| = %e\n", k+1, sqrt(rr_new));
        if (sqrt(rr_new) < p->tol * norm_b) { p->res = 0; break; }

        double beta = rr_new / rr_old;
        for (int i = 0; i < n; i++) d[i] = r[i] + beta * d[i];
        
        rr_old = rr_new;
    }
    free(r); free(d); free(Ad); free(Ax);
}

int PCG(struct CSR *A, double *b, double *x, void *P,
        struct CGParameters *p, int (*apply_precond)(int n, double*, double*, void*)) {
    
    int n = A->n;
    double *r = (double *)malloc(n * sizeof(double)); 
    double *z = (double *)malloc(n * sizeof(double)); 
    double *d = (double *)malloc(n * sizeof(double)); 
    double *Ad = (double *)malloc(n * sizeof(double)); 
    double *Ax = (double *)malloc(n * sizeof(double)); 

    double norm_b = sqrt(dot_product(n, b, b));
    if (norm_b == 0.0){
        for (int i = 0; i < n; i++) x[i] = 0;
        p->n_iter = 0;
        p->res = 0;
        return p->res; // BUG CORRIGÉ ICI
    }

    matXvecCSR(x, A, Ax);
    for (int i = 0; i < n; i++) r[i] = b[i] - Ax[i];

    double rr = dot_product(n, r, r);
    if (sqrt(rr) < p->tol * norm_b) {
        p->n_iter = 0;
        p->res = 0;
        free(r); free(z); free(d); free(Ad); free(Ax);
        return p->res;
    }

    apply_precond(n, r, z, P);
    for (int i = 0; i < n; i++) d[i] = z[i];

    double rz_old = dot_product(n, r, z);
    p->res = 1; 

    for (int k = 0; k < p->max_iter; k++) {
        p->n_iter = k + 1;
        matXvecCSR(d, A, Ad);
        double dAd = dot_product(n, d, Ad);
        
        if (dAd <= 0) { p->res = 2; break; }
        
        double alpha = rz_old / dAd;
        for (int i = 0; i < n; i++) {
            x[i] = x[i] + alpha * d[i];
            r[i] = r[i] - alpha * Ad[i];
        }

        rr = dot_product(n, r, r);
        
        /* Enregistrement pour Python */
        if (k < 50000) {
            c_residual_history[k] = sqrt(rr);
            c_iterations = k + 1;
        }

        if (p->verb > 0) printf("Iter %d: ||r|| = %e\n", k+1, sqrt(rr));
        if (sqrt(rr) < p->tol * norm_b) { p->res = 0; break; }

        apply_precond(n, r, z, P);
        double rz_new = dot_product(n, r, z);
        double beta = rz_new / rz_old;

        for (int i = 0; i < n; i++) d[i] = z[i] + beta * d[i];
        rz_old = rz_new;
    }
    
    free(r); free(z); free(d); free(Ad); free(Ax);
    return p->res;
}

/* ========================================================================= */
/* 6. FONCTION PASSERELLE POUR PYTHON CTYPES                                 */
/* ========================================================================= */
DLL_EXPORT int run_solve_ctypes(const char* filename, const char* precond) {
    c_iterations = 0; /* Reset l'historique */
    
    struct CSR *A = read_matrix_market(filename);
    if (!A) return -1;

    int n = A->n;
    double *b = (double*)malloc(n * sizeof(double));
    double *x = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) { b[i] = 1.0; x[i] = 0.0; }
    
    struct CGParameters p;
    p.max_iter = 50000;
    p.tol = 1e-10;
    p.verb = 0; /* Désactivé car on passe les infos silencieusement à Python */

    if (strcmp(precond, "diag") == 0) {
        void *P = build_diagonal_precond(A);
        PCG(A, b, x, P, &p, apply_precond_diagonal);
        free(P);
    } 
    else if (strcmp(precond, "ilu0") == 0) {
        void *P = build_ilu0_precond(A);
        PCG(A, b, x, P, &p, apply_precond_ilu0);
        freeCSR((struct CSR*)P);
    } 
    else {
        CG(A, b, x, &p);
    }

    free(b); free(x); freeCSR(A);
    return p.res;
}