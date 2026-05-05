import os

def generer_laplacien_2d_mtx(N, nom_fichier):
    """
    Génère une matrice SDP (Laplacien 2D) au format Matrix Market.
    Grille de taille N x N => Matrice de taille n = N^2.
    """
    n = N * N
    nnz = n + 2 * (n - N)
    
    with open(nom_fichier, 'w') as f:
        f.write("%%MatrixMarket matrix coordinate real symmetric\n")
        f.write(f"% Matrice de test Laplacien 2D (Grille {N}x{N}) - Taille {n}x{n}\n")
        f.write(f"{n} {n} {nnz}\n")
        
        for i in range(1, n + 1):
            f.write(f"{i} {i} 4.0\n")
            if i > 1 and (i - 1) % N != 0:
                f.write(f"{i} {i-1} -1.0\n")
            if i > N:
                f.write(f"{i} {i-N} -1.0\n")

if __name__ == "__main__":
    dossier = "matrices"
    os.makedirs(dossier, exist_ok=True)
    
    # La liste complète des grilles N. 
    # n = N^2 (100, 400, 1024, 2025, 3600, 6400, 10000)
    grilles_N = [10, 20, 32, 45, 60, 80, 100]
    
    print("Génération de l'arsenal complet de matrices en cours...")
    
    for N in grilles_N:
        n = N * N
        chemin = os.path.join(dossier, f"laplacien2d_{n}.mtx")
        generer_laplacien_2d_mtx(N, chemin)
        print(f" [+] Créée : {chemin} (Taille : {n} x {n})")
        
    print("\n✅ Terminé ! Toutes tes matrices sont prêtes dans le dossier 'matrices'.")