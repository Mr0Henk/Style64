from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results_books")
PLOTS = OUT / "plots"
PLOTS.mkdir(exist_ok=True)

v1 = np.load(OUT / "text_1_vectors.npy")
v2 = np.load(OUT / "text_2_vectors.npy")
centroids = np.load(OUT / "centroids.npy")
if centroids.ndim == 1:
    centroids = centroids[None, :]
c1, c2 = centroids[0], centroids[1]

print("book1:", v1.shape, "book2:", v2.shape)

# 1. Гистограммы попарных сходств
s11 = v1 @ v1.T
iu = np.triu_indices(len(v1), k=1)
sim11 = s11[iu]
s22 = v2 @ v2.T
iu2 = np.triu_indices(len(v2), k=1)
sim22 = s22[iu2]
sim12 = (v1 @ v2.T).ravel()

plt.figure(figsize=(9, 5))
plt.hist(sim11, bins=60, alpha=0.55, label="внутри book1", density=True)
plt.hist(sim22, bins=60, alpha=0.55, label="внутри book2", density=True)
plt.hist(sim12, bins=60, alpha=0.55, label="book1 ↔ book2", density=True)
plt.axvline(float(c1 @ c2), color="k", ls="--", label=f"центроиды: {float(c1 @ c2):.4f}")
plt.xlabel("Косинусное сходство фрагментов")
plt.ylabel("Плотность")
plt.title("Распределение сходства фрагментов")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "hist_similarity.png", dpi=160)
plt.close()

# 2. 2D-проекция (PCA через SVD)
X = np.vstack([v1, v2])
mean = X.mean(axis=0)
Xc = X - mean
_, _, Vt = np.linalg.svd(Xc, full_matrices=False)
coords = Xc @ Vt[:2].T
n1 = len(v1)
c_proj = (np.vstack([c1, c2]) - mean) @ Vt[:2].T

plt.figure(figsize=(9, 7))
plt.scatter(coords[:n1, 0], coords[:n1, 1], s=12, alpha=0.5, label="book1")
plt.scatter(coords[n1:, 0], coords[n1:, 1], s=12, alpha=0.5, label="book2")
plt.scatter(c_proj[:, 0], c_proj[:, 1], s=220, marker="*", c=["tab:blue", "tab:orange"],
            edgecolors="k", label="центроиды")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Карта фрагментов книг (PCA)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "pca_fragments.png", dpi=160)
plt.close()

# 3. Траектория сходства к своему центроиду
sim_to_center_1 = v1 @ c1
sim_to_center_2 = v2 @ c2

def moving_avg(x, w=9):
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")

plt.figure(figsize=(10, 5))
plt.plot(sim_to_center_1, alpha=0.25, color="tab:blue")
plt.plot(moving_avg(sim_to_center_1), color="tab:blue", lw=2, label="book1")
plt.plot(sim_to_center_2, alpha=0.25, color="tab:orange")
plt.plot(moving_avg(sim_to_center_2), color="tab:orange", lw=2, label="book2")
plt.xlabel("Номер фрагмента")
plt.ylabel("Сходство с центроидом книги")
plt.title("Траектория стиля по ходу книги")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "trajectory.png", dpi=160)
plt.close()

# 4. Топ непохожих фрагментов внутри своих книг
print("\nСамые atypical фрагменты book1 (индексы):")
for idx in np.argsort(sim_to_center_1)[:5]:
    print(f"  фрагмент {idx}: сходство {sim_to_center_1[idx]:.4f}")
print("Самые atypical фрагменты book2 (индексы):")
for idx in np.argsort(sim_to_center_2)[:5]:
    print(f"  фрагмент {idx}: сходство {sim_to_center_2[idx]:.4f}")

print("\nГрафики сохранены в", PLOTS.resolve())