import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import argparse

# 尝试导入 UMAP（可选）
try:
    import umap  # type: ignore
    HAS_UMAP = True
except Exception:
    HAS_UMAP = False

# --- 配置参数 ---
RANDOM_SEED = 42


def load_features(features_file):
    print(f"Loading all features from: {features_file}")
    try:
        feats = np.load(features_file, mmap_mode='r')
    except FileNotFoundError:
        print(f"Error: Feature file not found at {features_file}")
        return None
    except Exception as e:
        print(f"Error loading features: {e}")
        return None
    print(f"Total features shape: {feats.shape}")
    return feats


def get_indices(all_features, mode, curated_indices_file, n_random, n_full_sample, random_seed):
    total = all_features.shape[0]
    if mode == "curated":
        print(f"[{mode}] Loading curated indices from: {curated_indices_file}")
        try:
            idx = np.load(curated_indices_file)
        except Exception as e:
            print(f"Error loading curated indices: {e}")
            return None, None
        if idx.max() >= total:
            print(f"Error: index {idx.max()} exceeds feature size {total}")
            return None, None
        label = f"Curated ({idx.size})"
    elif mode == "random":
        n = min(n_random, total)
        print(f"[{mode}] Randomly sampling {n} / {total}")
        np.random.seed(random_seed)
        idx = np.random.choice(total, size=n, replace=False)
        label = f"Random ({idx.size})"
    elif mode == "full":
        n = min(n_full_sample, total)
        if n < total:
            print(f"[{mode}] Sampling {n} / {total} for visualization (set --full_use_all to disable)")
        idx = np.arange(total) if n_full_sample >= total else np.random.choice(total, size=n, replace=False)
        label = f"Full ({idx.size})"
    else:
        print(f"Unknown mode: {mode}")
        return None, None
    return idx, label


def run_pca(features, n_components, random_seed):
    print(f"Running PCA to {n_components} dims...")
    pca = PCA(n_components=n_components, random_state=random_seed)
    emb = pca.fit_transform(features)
    print(f"PCA explained variance (first 10): {pca.explained_variance_ratio_[:10]}")
    print(f"PCA total explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    return emb


def run_tsne(data, perplexity, n_iter, random_seed):
    print(f"Running t-SNE (perplexity={perplexity}, max_iter={n_iter}) ...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        max_iter=n_iter,
        random_state=random_seed,
        verbose=1,
    )
    return tsne.fit_transform(data)


def run_umap(data, n_neighbors, min_dist, random_seed):
    if not HAS_UMAP:
        raise RuntimeError("umap-learn 未安装，请先 pip install umap-learn")
    print(f"Running UMAP (n_neighbors={n_neighbors}, min_dist={min_dist}) ...")
    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_seed,
        verbose=True,
    )
    return reducer.fit_transform(data)


def plot_embedding(coords, title, output_path, s=5, alpha=0.6):
    plt.figure(figsize=(12, 12))
    plt.scatter(coords[:, 0], coords[:, 1], s=s, alpha=alpha)
    plt.title(title, fontsize=16)
    plt.xlabel("Component 1", fontsize=12)
    plt.ylabel("Component 2", fontsize=12)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")


def plot_comparison(pair, method_name, output_path, s=5, alpha=0.6):
    # pair: list of tuples (label, coords)
    plt.figure(figsize=(12, 6))
    for i, (label, coords) in enumerate(pair):
        ax = plt.subplot(1, 2, i + 1)
        ax.scatter(coords[:, 0], coords[:, 1], s=s, alpha=alpha)
        ax.set_title(label, fontsize=14)
        ax.set_xlabel(f"{method_name} 1", fontsize=10)
        ax.set_ylabel(f"{method_name} 2", fontsize=10)
        ax.grid(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved comparison: {output_path}")


def plot_overlay(coords, labels, pos_label, neg_label, method_name, output_path, s=5, alpha=0.6):
    # labels: 1 for selected (orange), 0 for unselected (blue)
    plt.figure(figsize=(10, 10))
    colors = np.where(labels == 1, "#FF8C00", "#1E90FF")  # orange for selected, blue for unselected
    plt.scatter(coords[:, 0], coords[:, 1], c=colors, s=s, alpha=alpha, label=None)
    # add legend handles
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label=neg_label, markerfacecolor="#1E90FF", markersize=6, alpha=0.9),
        Line2D([0], [0], marker="o", color="w", label=pos_label, markerfacecolor="#FF8C00", markersize=6, alpha=0.9),
    ]
    plt.legend(handles=legend_elements, loc="best")
    plt.title(f"{method_name} Overlay: {pos_label} vs {neg_label}", fontsize=14)
    plt.xlabel(f"{method_name} 1", fontsize=12)
    plt.ylabel(f"{method_name} 2", fontsize=12)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved overlay: {output_path}")


def process_mode(all_features, mode, curated_indices_file, n_random, n_full_sample, n_pca_components, random_seed, tsne_cfg, umap_cfg, output_dir):
    idx, label = get_indices(all_features, mode, curated_indices_file, n_random, n_full_sample, random_seed)
    if idx is None:
        return {}

    print(f"Extracting features for {label} ...")
    feats = all_features[idx]
    print(f"Shape: {feats.shape}")

    feats_pca = run_pca(feats, n_pca_components, random_seed)

    results = {"indices": idx}
    if tsne_cfg["enabled"]:
        tsne_coords = run_tsne(feats_pca, tsne_cfg["perplexity"], tsne_cfg["n_iter"], random_seed)
        tsne_title = f"t-SNE | {label}"
        tsne_path = os.path.join(output_dir, f"tsne_{mode}_{idx.size}_samples.png")
        plot_embedding(tsne_coords, tsne_title, tsne_path)
        results["tsne"] = {"coords": tsne_coords, "title": tsne_title, "path": tsne_path}

    if umap_cfg["enabled"]:
        umap_coords = run_umap(feats_pca, umap_cfg["n_neighbors"], umap_cfg["min_dist"], random_seed)
        umap_title = f"UMAP | {label}"
        umap_path = os.path.join(output_dir, f"umap_{mode}_{idx.size}_samples.png")
        plot_embedding(umap_coords, umap_title, umap_path)
        results["umap"] = {"coords": umap_coords, "title": umap_title, "path": umap_path}

    return results


def sample_negatives(total_size, exclude_indices, target_size, random_seed):
    exclude_set = set(exclude_indices.tolist())
    all_idx = np.arange(total_size)
    mask = np.ones(total_size, dtype=bool)
    mask[list(exclude_set)] = False
    candidates = all_idx[mask]
    if target_size > candidates.size:
        target_size = candidates.size
    np.random.seed(random_seed)
    return np.random.choice(candidates, size=target_size, replace=False)


def process_overlay(all_features, pos_indices, neg_target_size, n_pca_components, random_seed, tsne_cfg, umap_cfg, output_dir, name):
    total = all_features.shape[0]
    neg_indices = sample_negatives(total, pos_indices, neg_target_size, random_seed)
    stacked_indices = np.concatenate([pos_indices, neg_indices])
    labels = np.concatenate([np.ones_like(pos_indices), np.zeros_like(neg_indices)])

    print(f"[overlay-{name}] selected: {pos_indices.size}, unselected: {neg_indices.size}")
    feats = all_features[stacked_indices]

    feats_pca = run_pca(feats, n_pca_components, random_seed)

    if tsne_cfg["enabled"]:
        tsne_coords = run_tsne(feats_pca, tsne_cfg["perplexity"], tsne_cfg["n_iter"], random_seed)
        out_path = os.path.join(output_dir, f"tsne_overlay_{name}.png")
        plot_overlay(tsne_coords, labels, pos_label="Selected", neg_label="Unselected", method_name="t-SNE", output_path=out_path)

    if umap_cfg["enabled"]:
        umap_coords = run_umap(feats_pca, umap_cfg["n_neighbors"], umap_cfg["min_dist"], random_seed)
        out_path = os.path.join(output_dir, f"umap_overlay_{name}.png")
        plot_overlay(umap_coords, labels, pos_label="Selected", neg_label="Unselected", method_name="UMAP", output_path=out_path)


def main():
    parser = argparse.ArgumentParser(description="可视化特征：支持 t-SNE / UMAP，模式包括 full / curated / random，并生成对比图")
    parser.add_argument("--features_file", type=str, default="/mnt/huawei_deepcad/largedata_npy/ALLMISC_TILE/all_cell_features.npy", help="特征文件路径")
    parser.add_argument("--curated_indices_file", type=str, default="data/cell_curation_demo/curated_datasets/2r_mul1_10000_balanced_selection.npy", help="精选索引文件路径")
    parser.add_argument("--modes", nargs="+", choices=["full", "curated", "random"], default=["curated", "random"], help="需要可视化的模式列表")
    parser.add_argument("--n_random_samples", type=int, default=10000, help="随机抽样数量")
    parser.add_argument("--n_full_samples", type=int, default=10000, help="全量模式下的抽样数量（避免直接对12万做t-SNE）")
    parser.add_argument("--full_use_all", action="store_true", help="全量模式直接使用全部样本（可能非常慢）")
    parser.add_argument("--n_pca_components", type=int, default=50, help="PCA 维度")
    parser.add_argument("--perplexity", type=float, default=30, help="t-SNE perplexity")
    parser.add_argument("--n_iter", type=int, default=3000, help="t-SNE 迭代次数")
    parser.add_argument("--overlay_neg_size", type=int, default=10000, help="对比图中未选中的采样数量")
    parser.add_argument("--umap", action="store_true", help="启用 UMAP 可视化")
    parser.add_argument("--umap_n_neighbors", type=int, default=15, help="UMAP n_neighbors")
    parser.add_argument("--umap_min_dist", type=float, default=0.1, help="UMAP min_dist")
    parser.add_argument("--output_dir", type=str, default=".", help="输出目录")
    parser.add_argument("--random_seed", type=int, default=RANDOM_SEED, help="随机种子")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    tsne_cfg = {"enabled": True, "perplexity": args.perplexity, "n_iter": args.n_iter}
    umap_cfg = {"enabled": args.umap, "n_neighbors": args.umap_n_neighbors, "min_dist": args.umap_min_dist}

    if umap_cfg["enabled"] and not HAS_UMAP:
        print("UMAP 未安装，将跳过 UMAP。安装: pip install umap-learn")
        umap_cfg["enabled"] = False

    all_features = load_features(args.features_file)
    if all_features is None:
        return

    if args.full_use_all:
        args.n_full_samples = all_features.shape[0]

    all_results = {}
    for mode in args.modes:
        res = process_mode(
            all_features,
            mode,
            args.curated_indices_file,
            args.n_random_samples,
            args.n_full_samples,
            args.n_pca_components,
            args.random_seed,
            tsne_cfg,
            umap_cfg,
            args.output_dir,
        )
        all_results[mode] = res

    # 生成对比图：full vs curated, full vs random（如果都存在）
    for method in ["tsne", "umap"]:
        if method == "umap" and not umap_cfg["enabled"]:
            continue

        if "full" in all_results and all_results["full"].get(method):
            full_coords = all_results["full"][method]["coords"]
            full_label = all_results["full"][method]["title"]

            if "curated" in all_results and all_results["curated"].get(method):
                curated_coords = all_results["curated"][method]["coords"]
                curated_label = all_results["curated"][method]["title"]
                out_path = os.path.join(args.output_dir, f"{method}_full_vs_curated.png")
                plot_comparison([(full_label, full_coords), (curated_label, curated_coords)], method.upper(), out_path)

            if "random" in all_results and all_results["random"].get(method):
                rand_coords = all_results["random"][method]["coords"]
                rand_label = all_results["random"][method]["title"]
                out_path = os.path.join(args.output_dir, f"{method}_full_vs_random.png")
                plot_comparison([(full_label, full_coords), (rand_label, rand_coords)], method.upper(), out_path)

    # 生成单图叠加：蓝色未选中 vs 橙色选中（full 基准）
    if "full" in all_results and "curated" in all_results and all_results["curated"].get("indices") is not None:
        try:
            process_overlay(
                all_features,
                pos_indices=all_results["curated"]["indices"],
                neg_target_size=args.overlay_neg_size,
                n_pca_components=args.n_pca_components,
                random_seed=args.random_seed,
                tsne_cfg=tsne_cfg,
                umap_cfg=umap_cfg,
                output_dir=args.output_dir,
                name="full_curated",
            )
        except Exception as e:
            print(f"Overlay full vs curated failed: {e}")

    if "full" in all_results and "random" in all_results and all_results["random"].get("indices") is not None:
        try:
            process_overlay(
                all_features,
                pos_indices=all_results["random"]["indices"],
                neg_target_size=args.overlay_neg_size,
                n_pca_components=args.n_pca_components,
                random_seed=args.random_seed,
                tsne_cfg=tsne_cfg,
                umap_cfg=umap_cfg,
                output_dir=args.output_dir,
                name="full_random",
            )
        except Exception as e:
            print(f"Overlay full vs random failed: {e}")


if __name__ == "__main__":
    main()

