import ctypes
import time
import os
import matplotlib.pyplot as plt

# 1. Configuration de la bibliothèque C
DLL_PATH = os.path.abspath("./devoir_3.dll")

try:
    solver_lib = ctypes.CDLL(DLL_PATH)
except OSError:
    print(f"Erreur : Impossible de charger {DLL_PATH}.")
    exit(1)

solver_lib.run_solve_ctypes.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
solver_lib.run_solve_ctypes.restype = ctypes.c_int

c_residuals_type = ctypes.c_double * 50000
c_residuals_array = c_residuals_type.in_dll(solver_lib, "c_residual_history")
c_iters = ctypes.c_int.in_dll(solver_lib, "c_iterations")

PRECONDITIONERS = ["none", "diag", "ilu0"]

def run_solver(matrix_path, precond):
    print(f"  -> Exécution avec {precond.upper()}...")
    
    b_path = matrix_path.encode('utf-8')
    b_precond = precond.encode('utf-8')
    
    start_time = time.time()
    res_code = solver_lib.run_solve_ctypes(b_path, b_precond)
    exec_time = time.time() - start_time
    
    if res_code == 2:
        print("     Attention : Divergence ou matrice non-définie positive.")
    
    iters = c_iters.value
    residuals = [c_residuals_array[i] for i in range(iters)]
    
    return residuals, iters, exec_time

def plot_convergence(matrix_name, results_dict):
    """ Trace le graphique de convergence avec ligne épaisse pour NONE """
    plt.figure(figsize=(10, 6))
    
    # On définit des couleurs fixes pour éviter que ça change
    colors = {"none": "#1f77b4", "diag": "#ff7f0e", "ilu0": "#2ca02c"}
    
    for precond, data in results_dict.items():
        residuals = data['residuals']
        if residuals:
            # Modification demandée : ligne large pour NONE (bleu) pour qu'on la voie derrière DIAG
            lw = 4 if precond == "none" else 2
            
            plt.semilogy(residuals, 
                         label=f"{precond.upper()} (iters: {data['iters']})", 
                         linewidth=lw, 
                         color=colors[precond])
            
    plt.title(f"Convergence - Matrice: {matrix_name}")
    plt.xlabel("Nombre d'itérations")
    plt.ylabel("Norme du résidu $||r||$ (échelle log)")
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.legend()
    plt.savefig(f"convergence_{matrix_name}.png", dpi=300, bbox_inches='tight')
    plt.close()

def main():
    # Nos nouvelles matrices générées (Laplacien 2D)
    matrices = [
            "laplacien2d_100.mtx",
            "laplacien2d_400.mtx",
            "laplacien2d_1024.mtx",
            "laplacien2d_2025.mtx",  # Ta fameuse N=45
            "laplacien2d_3600.mtx",
            "laplacien2d_6400.mtx",
            "laplacien2d_10000.mtx"  # La boss finale N=100
        ]
    mat_dir = "./matrices"
    
    stats_time = {p: [] for p in PRECONDITIONERS}
    matrix_sizes = [] # Pour stocker la taille (ex: 400, 1600...)

    for matrix in matrices:
        matrix_path = os.path.join(mat_dir, matrix)
        if not os.path.exists(matrix_path):
            print(f"Fichier manquant : {matrix_path}")
            continue
            
        mat_name = matrix.split('.')[0]
        print(f"\n--- Analyse de {mat_name} ---")
        
        # Extraction de la taille de la matrice à partir du nom
        try:
            size = int(mat_name.split('_')[-1])
            matrix_sizes.append(size)
        except ValueError:
            matrix_sizes.append(len(matrix_sizes)) # Fallback si le nom ne contient pas de chiffre
        
        matrix_results = {}
        for precond in PRECONDITIONERS:
            residuals, iters, t = run_solver(matrix_path, precond)
            matrix_results[precond] = {'residuals': residuals, 'iters': iters, 'time': t}
            stats_time[precond].append(t)
            
        plot_convergence(mat_name, matrix_results)

    # --- NOUVEAU GRAPHIQUE : Temps d'exécution en fonction de la taille ---
    if matrix_sizes:
        plt.figure(figsize=(10, 6))
        colors = {"none": "#1f77b4", "diag": "#ff7f0e", "ilu0": "#2ca02c"}
        markers = {"none": "o", "diag": "s", "ilu0": "^"}
        
        for precond in PRECONDITIONERS:
            plt.plot(matrix_sizes, stats_time[precond], 
                     label=precond.upper(), 
                     marker=markers[precond], 
                     linewidth=2,
                     color=colors[precond])
            
        plt.title("Évolution du temps de résolution selon la taille de la matrice")
        plt.xlabel("Taille de la matrice (n = lignes = colonnes)")
        plt.ylabel("Temps d'exécution total (secondes)")
        plt.grid(True, ls="--", alpha=0.7)
        plt.legend()
        plt.savefig("evolution_temps_taille.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    print("\nBenchmark terminé ! Regarde les nouveaux PNG (y compris l'évolution du temps).")

if __name__ == "__main__":
    main()