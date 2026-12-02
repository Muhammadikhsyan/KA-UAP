import time
import bisect
import numpy as np
import matplotlib.pyplot as plt


def validasi_input(data, k, initial_centroids):
    if data is None or len(data) == 0:
        raise ValueError("Dataset tidak boleh kosong.")
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("Jumlah cluster (K) harus berupa bilangan bulat positif (> 0).")
    if k > len(data):
        raise ValueError(f"Jumlah cluster (K={k}) tidak boleh melebihi jumlah data ({len(data)}).")
    if len(initial_centroids) != k:
        raise ValueError("Jumlah centroid awal harus sama dengan nilai K.")


def tangani_cluster_kosong(data, current_centroids, idx_kosong):
    jarak_ke_terdekat = np.array([np.min(np.abs(current_centroids - x)) for x in data])
    urutan_terjauh = np.argsort(jarak_ke_terdekat)[::-1]

    for idx_data in urutan_terjauh:
        kandidat = data[idx_data]
        if not np.any(np.isclose(current_centroids, kandidat, atol=1e-12)):
            return kandidat

    return data[idx_kosong % len(data)]


def hitung_sse_dari_cluster(clusters, centroids):
    """Menghitung Sum of Squared Errors (SSE) = Σ (x_i - c_i)^2 berdasarkan anggota cluster final."""
    sse = 0.0
    for j, anggota in enumerate(clusters):
        c_j = centroids[j]
        for x in anggota:
            sse += (x - c_j) ** 2
    return sse


def standard_1d_kmeans(data, k, initial_centroids, max_iter=100, tol=1e-6):
    validasi_input(data, k, initial_centroids)

    data = np.asarray(data, dtype=float)
    centroids = np.sort(np.asarray(initial_centroids, dtype=float).copy())
    n = len(data)
    labels = np.zeros(n, dtype=int)

    for iterasi in range(1, max_iter + 1):
        clusters = [[] for _ in range(k)]

        for i in range(n):
            jarak_terdekat = float("inf")
            cluster_terpilih = 0
            for j in range(k):
                jarak = abs(data[i] - centroids[j])
                if jarak < jarak_terdekat:
                    jarak_terdekat = jarak
                    cluster_terpilih = j
            clusters[cluster_terpilih].append(data[i])
            labels[i] = cluster_terpilih

        new_centroids = centroids.copy()
        for j in range(k):
            if len(clusters[j]) > 0:
                new_centroids[j] = np.mean(clusters[j])
            else:
                new_centroids[j] = tangani_cluster_kosong(data, new_centroids, j)

        if np.max(np.abs(new_centroids - centroids)) <= tol:
            centroids = new_centroids
            break

        centroids = new_centroids

    centroids = np.sort(centroids)
    clusters = [[] for _ in range(k)]
    for i in range(n):
        jarak_terdekat = float("inf")
        cluster_terpilih = 0
        for j in range(k):
            jarak = abs(data[i] - centroids[j])
            if jarak < jarak_terdekat:
                jarak_terdekat = jarak
                cluster_terpilih = j
        clusters[cluster_terpilih].append(data[i])
        labels[i] = cluster_terpilih

    sse = hitung_sse_dari_cluster(clusters, centroids)
    return centroids, labels, clusters, sse, iterasi


def binary_search_1d_kmeans(data, k, initial_centroids, max_iter=100, tol=1e-6):
    validasi_input(data, k, initial_centroids)

    data = np.asarray(data, dtype=float)
    centroids = np.sort(np.asarray(initial_centroids, dtype=float).copy())
    n = len(data)
    labels = np.zeros(n, dtype=int)

    for iterasi in range(1, max_iter + 1):
        centroids = np.sort(centroids)
        sorted_centroids_list = centroids.tolist()
        clusters = [[] for _ in range(k)]

        for i in range(n):
            x = data[i]
            pos = bisect.bisect_left(sorted_centroids_list, x)

            if pos == 0:
                cluster_terpilih = 0
            elif pos == k:
                cluster_terpilih = k - 1
            else:
                jarak_kiri = abs(x - sorted_centroids_list[pos - 1])
                jarak_kanan = abs(x - sorted_centroids_list[pos])
                if jarak_kiri <= jarak_kanan:
                    cluster_terpilih = pos - 1
                else:
                    cluster_terpilih = pos

            clusters[cluster_terpilih].append(x)
            labels[i] = cluster_terpilih

        new_centroids = centroids.copy()
        for j in range(k):
            if len(clusters[j]) > 0:
                new_centroids[j] = np.mean(clusters[j])
            else:
                new_centroids[j] = tangani_cluster_kosong(data, new_centroids, j)

        if np.max(np.abs(new_centroids - centroids)) <= tol:
            centroids = new_centroids
            break

        centroids = new_centroids

    centroids = np.sort(centroids)
    sorted_centroids_list = centroids.tolist()
    clusters = [[] for _ in range(k)]
    for i in range(n):
        x = data[i]
        pos = bisect.bisect_left(sorted_centroids_list, x)
        if pos == 0:
            cluster_terpilih = 0
        elif pos == k:
            cluster_terpilih = k - 1
        else:
            jarak_kiri = abs(x - sorted_centroids_list[pos - 1])
            jarak_kanan = abs(x - sorted_centroids_list[pos])
            cluster_terpilih = (pos - 1) if jarak_kiri <= jarak_kanan else pos

        clusters[cluster_terpilih].append(x)
        labels[i] = cluster_terpilih

    sse = hitung_sse_dari_cluster(clusters, centroids)
    return centroids, labels, clusters, sse, iterasi


def tampilkan_hasil(nama_algo, centroids, clusters, sse, iterasi, exec_time):
    print(f"=== {nama_algo} ===")
    print(f"Jumlah Iterasi : {iterasi}")
    print(f"Nilai SSE      : {sse:.6f}")
    print(f"Execution Time : {exec_time:.8f} detik")
    for idx, (c, anggota) in enumerate(zip(centroids, clusters)):
        anggota_str = [round(float(val), 2) for val in sorted(anggota)]
        print(f"  Cluster {idx + 1} | Centroid = {c:.4f} | Anggota ({len(anggota)}): {anggota_str}")
    print()


def visualisasi_hasil(data, res_std, res_bs):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    warna = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    rng = np.random.default_rng(123)
    y_jitter = rng.uniform(-0.15, 0.15, size=len(data))

    daftar_hasil = [
        ("Standard 1D K-Means", res_std),
        ("1D K-Means Binary Search Centroid", res_bs),
    ]

    for ax, (judul, (centroids, labels, _, sse, _)) in zip(axes, daftar_hasil):
        for j in range(len(centroids)):
            mask = labels == j
            ax.scatter(
                data[mask],
                y_jitter[mask],
                color=warna[j % len(warna)],
                label=f"Cluster {j + 1}",
                s=65,
                alpha=0.85,
                edgecolors="black",
            )
            ax.scatter(
                centroids[j],
                0,
                color=warna[j % len(warna)],
                marker="X",
                s=220,
                edgecolors="black",
                linewidths=1.5,
                zorder=5,
            )
            ax.annotate(
                f"C{j + 1}: {centroids[j]:.2f}",
                (centroids[j], 0.22),
                ha="center",
                fontsize=9,
                fontweight="bold",
            )

        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.set_ylim(-0.45, 0.45)
        ax.set_yticks([])
        ax.set_ylabel("Jitter")
        ax.set_title(f"{judul} (SSE = {sse:.4f})")
        ax.legend(loc="upper right", ncol=len(centroids))
        ax.grid(axis="x", linestyle=":", alpha=0.6)

    axes[-1].set_xlabel("Nilai Data 1D")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    dataset = np.array([
        12.0, 14.5, 15.0, 13.2, 16.8, 11.5, 14.0,
        45.0, 48.5, 50.0, 47.2, 52.1, 46.0, 49.3,
        82.0, 85.5, 88.0, 84.1, 90.2, 86.7, 83.4,
    ])

    K = 3
    MAX_ITER = 100
    TOL = 1e-6

    rng_init = np.random.default_rng(10)
    centroid_awal = np.sort(rng_init.choice(dataset, size=K, replace=False))

    print("Dataset        :", dataset.tolist())
    print("Jumlah Cluster :", K)
    print("Centroid Awal  :", np.round(centroid_awal, 4).tolist())
    print("-" * 65)

    t0_std = time.perf_counter()
    centroids_std, labels_std, clusters_std, sse_std, iter_std = standard_1d_kmeans(
        dataset, K, centroid_awal, max_iter=MAX_ITER, tol=TOL
    )
    t1_std = time.perf_counter()
    waktu_std = t1_std - t0_std

    t0_bs = time.perf_counter()
    centroids_bs, labels_bs, clusters_bs, sse_bs, iter_bs = binary_search_1d_kmeans(
        dataset, K, centroid_awal, max_iter=MAX_ITER, tol=TOL
    )
    t1_bs = time.perf_counter()
    waktu_bs = t1_bs - t0_bs

    tampilkan_hasil("Standard 1D K-Means", centroids_std, clusters_std, sse_std, iter_std, waktu_std)
    tampilkan_hasil("1D K-Means Binary Search Centroid", centroids_bs, clusters_bs, sse_bs, iter_bs, waktu_bs)

    anggota_identik = all(
        np.array_equal(np.sort(c1), np.sort(c2))
        for c1, c2 in zip(clusters_std, clusters_bs)
    )
    centroid_identik = np.allclose(centroids_std, centroids_bs, atol=1e-12)
    sse_identik = np.isclose(sse_std, sse_bs, atol=1e-12)
    iterasi_konsisten = iter_std == iter_bs
    speedup = waktu_std / waktu_bs if waktu_bs > 0 else 0.0

    print("=== Verifikasi Kesetaraan & Perbandingan Performa ===")
    print(f"Anggota Cluster Identik : {anggota_identik}")
    print(f"Centroid Akhir Identik  : {centroid_identik}")
    print(f"Nilai SSE Identik       : {sse_identik} (Selisih = {abs(sse_std - sse_bs):.12f})")
    print(f"Jumlah Iterasi Konsisten: {iterasi_konsisten} (Standard = {iter_std}, Binary Search = {iter_bs})")
    print(f"Rasio Kecepatan         : {speedup:.2f}x (Standard / Binary Search)")

    visualisasi_hasil(
        dataset,
        (centroids_std, labels_std, clusters_std, sse_std, iter_std),
        (centroids_bs, labels_bs, clusters_bs, sse_bs, iter_bs),
    )
