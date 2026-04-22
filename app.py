"""
app.py — Pixel-art sprite segmentation API (pixel-exact edition)
=================================================================

Pipeline:
  RGBA → fg_mask (morphological reconstruction) →
  color quantization (Lab k-means) →
  per-color connected components (skimage.measure.label) →
  regionprops (area, centroid, mean_intensity) →
  adjacency detection (vectorized H/V/D neighbor scan) →
  RAG edges (Lab ΔE76 distance) →
  difficulty scoring →
  output JSON

Fixes vs previous version:
  [1] build_edges: weight dùng Lab ΔE76 thay RGB Euclidean
  [2] find_adjacency/collect_pairs: guard empty mask trước column_stack
  [3] build_pixel_regions: min_size = 0.2% thay 0.8%
  [4] build_pixel_regions: snap centroid nếu hình lõm
  [5] build_label_png: bỏ /255 sai sau label2rgb
  [6] compute_difficulty: recalibrate threshold sang Lab ΔE scale
  [7] suggest_params: detect pixel art bằng unique_ratio + entropy
  [8] suggest_params: merge_thresh calibrated theo Lab ΔE units
"""

import io
import base64
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from scipy import ndimage
from skimage import color, filters, morphology, measure, segmentation
from skimage.morphology import reconstruction
from sklearn.cluster import MiniBatchKMeans

app = Flask(__name__)
CORS(app)

MAX_DIM = 200


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def read_image(file) -> Image.Image:
    img_bytes = file.read()
    if not img_bytes:
        raise ValueError("Empty file")
    return Image.open(io.BytesIO(img_bytes)).convert("RGBA")


def resize_img(img: Image.Image, max_dim: int = MAX_DIM) -> Image.Image:
    """NEAREST resize để giữ pixel-exact boundary."""
    w, h = img.size
    if w <= max_dim and h <= max_dim:
        return img
    scale = min(max_dim / w, max_dim / h)
    return img.resize((round(w * scale), round(h * scale)), Image.NEAREST)


def flatten_alpha(img: Image.Image) -> np.ndarray:
    """RGBA → RGB white background, uint8 H×W×3."""
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bg.paste(img, mask=img.split()[3])
    return np.array(bg, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Foreground mask
# ---------------------------------------------------------------------------

def build_foreground_mask(img_np: np.ndarray, alpha_map: np.ndarray) -> np.ndarray:
    """
    Trả về boolean mask H×W: True = foreground pixel.
    Case 1 — Ảnh có alpha: mask = alpha >= 0.5.
    Case 2 — Ảnh không alpha: morphological reconstruction by erosion.
    """
    has_transparency = bool(np.any(alpha_map < 0.5))
    if has_transparency:
        return alpha_map >= 0.5

    gray      = color.rgb2gray(img_np)
    total_px  = gray.size
    corners   = [gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1]]
    bg_bright = np.mean(corners) > 0.5

    if bg_bright:
        seed             = np.copy(gray)
        seed[1:-1, 1:-1] = gray.max()
        filled           = reconstruction(seed, gray, method='erosion')
        fg_rough         = (filled - gray) > 0.02
    else:
        try:
            thresh = filters.threshold_otsu(gray)
        except Exception:
            thresh = 0.5
        fg_rough = gray > thresh

    fg_filled = ndimage.binary_fill_holes(fg_rough)
    min_size  = max(int(total_px * 0.005), 9)
    fg_clean  = morphology.remove_small_objects(fg_filled.copy(), min_size=min_size, connectivity=2)
    fg_final  = morphology.binary_closing(fg_clean, morphology.disk(3))

    if fg_final.sum() < total_px * 0.05:
        try:
            thresh = filters.threshold_otsu(gray)
        except Exception:
            thresh = 0.5
        fg_final = gray < thresh if bg_bright else gray > thresh
        fg_final = ndimage.binary_fill_holes(fg_final)
        fg_final = morphology.remove_small_objects(fg_final.copy(), min_size=min_size, connectivity=2)

    return fg_final.astype(bool)


# ---------------------------------------------------------------------------
# Color quantization (Lab k-means)
# ---------------------------------------------------------------------------

def quantize_colors(img_np: np.ndarray, fg_mask: np.ndarray,
                    n_colors: int, color_tol: float):
    """
    Giảm số màu về n_colors bằng k-means trong Lab color space.
    color_tol: Lab ΔE threshold để merge palette entries gần nhau.
    """
    h, w      = img_np.shape[:2]
    lab_img   = color.rgb2lab(img_np.astype(float) / 255.0)
    fg_pixels = lab_img[fg_mask]

    if len(fg_pixels) == 0:
        return np.full((h, w), -1, dtype=np.int32), 0, np.array([]), np.array([])

    rgb_fg     = img_np[fg_mask]
    unique_rgb = len(np.unique(rgb_fg.reshape(-1, 3), axis=0))
    n_colors   = min(n_colors, max(unique_rgb, 1))

    km = MiniBatchKMeans(n_clusters=n_colors, random_state=42, n_init=3, max_iter=100)
    km.fit(fg_pixels)
    centers = km.cluster_centers_

    merged_id = _merge_close_centers(centers, color_tol)
    n_merged  = int(merged_id.max()) + 1 if len(merged_id) > 0 else 0

    raw_ids    = km.predict(fg_pixels)
    merged_ids = merged_id[raw_ids]

    color_id          = np.full((h, w), -1, dtype=np.int32)
    color_id[fg_mask] = merged_ids

    return color_id, n_merged, centers, merged_id


def _merge_close_centers(centers: np.ndarray, tol: float) -> np.ndarray:
    """Union-Find: merge k-means centers có Lab ΔE < tol."""
    n      = len(centers)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(centers[i] - centers[j]) < tol:
                union(i, j)

    roots  = [find(i) for i in range(n)]
    unique = {r: idx for idx, r in enumerate(dict.fromkeys(roots))}
    return np.array([unique[r] for r in roots], dtype=np.int32)


# ---------------------------------------------------------------------------
# Pixel-exact connected components + regionprops
# ---------------------------------------------------------------------------

def build_pixel_regions(color_id: np.ndarray, fg_mask: np.ndarray,
                        img_np: np.ndarray, n_merged: int) -> tuple:
    """
    Connected components per color ID, 8-connected.

    FIX [3]: min_size = 0.2% (từ 0.8%) → giữ chi tiết nhỏ pixel art (mắt, mũi).
    FIX [4]: snap centroid về pixel thuộc region nếu hình lõm.
    """
    h, w       = color_id.shape
    labels     = np.zeros((h, w), dtype=np.int32)
    next_label = 1
    region_info_map = {}

    total_fg = float(fg_mask.sum()) or 1.0
    min_size = max(int(total_fg * 0.002), 4)   # FIX [3]

    for cid in range(n_merged):
        bin_mask = (color_id == cid)
        if not np.any(bin_mask):
            continue

        cc_labels = measure.label(bin_mask, connectivity=2)
        props     = measure.regionprops(cc_labels, intensity_image=img_np)

        for prop in props:
            component_mask         = cc_labels == prop.label
            labels[component_mask] = next_label

            mc     = prop.mean_intensity   # shape (3,) = RGB mean
            cx, cy = prop.centroid         # row, col

            # FIX [4]: snap centroid nếu rơi ngoài region
            crow, ccol = int(round(cx)), int(round(cy))
            if not (0 <= crow < h and 0 <= ccol < w and component_mask[crow, ccol]):
                ys, xs  = np.where(component_mask)
                dists   = (ys - cx) ** 2 + (xs - cy) ** 2
                nearest = np.argmin(dists)
                cx, cy  = float(ys[nearest]), float(xs[nearest])

            region_info_map[next_label] = {
                "id":         next_label,
                "color_id":   int(cid),
                "cx":         round(float(cy), 1),
                "cy":         round(float(cx), 1),
                "size":       int(prop.area),
                "opaqueSize": int(prop.area),
                "isBg":       False,
                "isTiny":     bool(prop.area < min_size),
                "r":          round(float(mc[0]), 1),
                "g":          round(float(mc[1]), 1),
                "b":          round(float(mc[2]), 1),
            }
            next_label += 1

    return labels, list(region_info_map.values()), region_info_map


# ---------------------------------------------------------------------------
# Adjacency detection (vectorized)
# ---------------------------------------------------------------------------

def find_adjacency(labels: np.ndarray) -> dict:
    """
    Vectorized H/V/D neighbor scan O(H×W).
    FIX [2]: guard empty mask trước column_stack — tránh crash ValueError.
    """
    adj = {}

    def collect_pairs(a_arr, b_arr):
        mask = (a_arr != b_arr) & (a_arr > 0) & (b_arr > 0)
        if not np.any(mask):          # FIX [2]
            return
        pairs = np.column_stack([a_arr[mask], b_arr[mask]])
        for a, b in pairs:
            adj[(min(int(a), int(b)), max(int(a), int(b)))] = True

    collect_pairs(labels[:, :-1],   labels[:, 1:])
    collect_pairs(labels[:-1, :],   labels[1:, :])
    collect_pairs(labels[:-1, :-1], labels[1:, 1:])
    collect_pairs(labels[:-1, 1:],  labels[1:, :-1])

    return adj


# ---------------------------------------------------------------------------
# Build RAG edges — Lab ΔE76
# ---------------------------------------------------------------------------

def build_edges(adj: dict, region_info_map: dict, merge_thresh: float) -> list:
    """
    Edge weight = Lab ΔE76 giữa mean colors.

    FIX [1]: dùng Lab ΔE76 thay RGB Euclidean — consistent với Lab k-means.
    Scale ΔE76: ~0–100. ΔE < 5 = hard to distinguish, ΔE > 20 = clearly different.
    Nodes lưu RGB để render; convert sang Lab chỉ để tính weight.
    """
    edges = []
    for (a, b) in adj:
        na = region_info_map.get(a)
        nb = region_info_map.get(b)
        if not na or not nb or na["isBg"] or nb["isBg"]:
            continue

        lab_a = color.rgb2lab(np.array([[[na["r"], na["g"], na["b"]]]], dtype=np.float64) / 255.0)[0, 0]
        lab_b = color.rgb2lab(np.array([[[nb["r"], nb["g"], nb["b"]]]], dtype=np.float64) / 255.0)[0, 0]
        w     = float(np.linalg.norm(lab_a - lab_b))

        edges.append({"a": a, "b": b, "w": round(w, 2), "merge": w < merge_thresh})

    edges.sort(key=lambda e: e["w"])
    return edges


# ---------------------------------------------------------------------------
# Render segmented PNG
# ---------------------------------------------------------------------------

def build_label_png(labels: np.ndarray, regions_list: list,
                    arr_rgba: np.ndarray, img_np: np.ndarray) -> str:
    """
    FIX [5]: color.label2rgb trả về float [0,1] — không chia thêm /255.
    Bản cũ chia /255 làm range [0,1] → [0,0.004] → ảnh gần như đen.
    """
    alpha_map  = arr_rgba[:, :, 3].astype(float) / 255.0
    orig_float = img_np.astype(float) / 255.0

    # FIX [5]: out đã là float [0,1], dùng trực tiếp
    out = color.label2rgb(labels, img_np, kind='avg', bg_label=0, bg_color=(1.0, 1.0, 1.0))

    bg_mask          = labels == 0
    transparent_mask = alpha_map < 0.5
    opaque_bg_mask   = bg_mask & ~transparent_mask

    out[transparent_mask] = np.array([0.94, 0.94, 0.94])
    out[opaque_bg_mask]   = orig_float[opaque_bg_mask] * 0.30 + np.array([0.70, 0.70, 0.70])

    out = segmentation.mark_boundaries(out, labels, color=(0.08, 0.08, 0.08), outline_color=None, mode='inner')

    img_out = Image.fromarray((out * 255).clip(0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img_out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Difficulty scoring
# ---------------------------------------------------------------------------

def compute_difficulty(sig_nodes: list, sig_edges: list) -> dict:
    """
    FIX [6]: threshold recalibrated cho Lab ΔE scale (~0–100):
      high_amb:    ΔE < 10  (trước RGB < 50)
      med_amb:     ΔE 10–30 (trước RGB 50–150)
      low_contrast: normalize trên 50 (trước 350)
    """
    n     = len(sig_nodes)
    empty = {
        "score": 0, "label": "Easy", "normR": 0, "ambiguity": 0,
        "lowContrast": 0, "fragmentation": 0, "p50": 0,
        "highAmb": 0, "medAmb": 0, "distinctColors": 0,
    }
    if n == 0 or not sig_edges:
        return empty

    ws  = sorted(e["w"] for e in sig_edges)
    p50 = ws[len(ws) // 2]

    # FIX [6]
    high_amb  = sum(1 for w in ws if w < 10)         / len(ws)
    med_amb   = sum(1 for w in ws if 10 <= w <= 30)  / len(ws)
    ambiguity = high_amb * 0.7 + med_amb * 0.3

    norm_r       = min(n / 30.0, 1.0)
    low_contrast = 1.0 - min(p50 / 50.0, 1.0)  # FIX [6]

    buckets = set(
        (round(nd["r"] / 32) * 32, round(nd["g"] / 32) * 32, round(nd["b"] / 32) * 32)
        for nd in sig_nodes
        if not (nd["r"] > 235 and nd["g"] > 235 and nd["b"] > 235)
    )
    distinct  = max(len(buckets), 1)
    norm_frag = min(max((n / min(distinct, n) - 1) / 2.0, 0.0), 1.0)

    score     = norm_r * 0.20 + ambiguity * 0.40 + low_contrast * 0.25 + norm_frag * 0.15
    label_str = "Easy" if score < 0.25 else ("Medium" if score < 0.50 else "Hard")

    return {
        "score":          round(score, 4),
        "label":          label_str,
        "normR":          round(norm_r, 3),
        "ambiguity":      round(ambiguity, 3),
        "lowContrast":    round(low_contrast, 3),
        "fragmentation":  round(norm_frag, 3),
        "p50":            round(p50, 1),
        "highAmb":        round(high_amb, 3),
        "medAmb":         round(med_amb, 3),
        "distinctColors": distinct,
    }


# ---------------------------------------------------------------------------
# Auto-suggest params
# ---------------------------------------------------------------------------

def suggest_params(img_np: np.ndarray, fg_mask: np.ndarray) -> dict:
    """
    FIX [7]: detect pixel art bằng unique_ratio + norm_entropy → color_tol = 4.
    FIX [8]: merge_thresh trả về Lab ΔE units (không phải RGB units).
    """
    flat_fg = img_np.reshape(-1, 3)[fg_mask.flatten()].astype(float)
    if len(flat_fg) == 0:
        return {"n_colors": 16, "color_tol": 8.0, "merge_thresh": 10}

    unique_32 = len(set(
        (int(r // 32 * 32), int(g // 32 * 32), int(b // 32 * 32))
        for r, g, b in flat_fg
    ))
    n_colors = int(np.clip(unique_32 * 1.5, 4, 48))

    fm   = fg_mask
    both = fm[:, :-1] & fm[:, 1:]
    diff = np.sqrt(np.sum(
        (img_np[:, :-1].astype(float) - img_np[:, 1:].astype(float)) ** 2, axis=2
    ))
    avg_contrast = float(diff[both].mean()) if np.any(both) else 50.0

    # FIX [7]: tín hiệu pixel art
    total_fg_px  = len(flat_fg)
    unique_exact = len(np.unique(flat_fg.reshape(-1, 3).astype(np.uint8), axis=0))
    unique_ratio = unique_exact / total_fg_px

    gray_fg   = 0.299 * flat_fg[:, 0] + 0.587 * flat_fg[:, 1] + 0.114 * flat_fg[:, 2]
    hist, _   = np.histogram(gray_fg, bins=32, range=(0, 255))
    hist_norm = hist / hist.sum()
    nonzero   = hist_norm[hist_norm > 0]
    entropy   = -float(np.sum(nonzero * np.log2(nonzero)))
    norm_entropy = entropy / np.log2(32)

    is_pixel_art = (unique_ratio < 0.02) and (norm_entropy < 0.55)

    if is_pixel_art:
        color_tol = 4.0
    elif avg_contrast > 60:
        color_tol = 6.0
    elif avg_contrast > 30:
        color_tol = 10.0
    else:
        color_tol = 15.0

    # FIX [8]: merge_thresh trong Lab ΔE units
    merge_thresh = 8 if is_pixel_art else int(np.clip(avg_contrast * 0.12, 8, 15))

    return {
        "n_colors":    n_colors,
        "color_tol":   color_tol,
        "merge_thresh": merge_thresh,
    }


# ---------------------------------------------------------------------------
# Main route
# ---------------------------------------------------------------------------

@app.route("/analyze", methods=["POST"])
def analyze():
    file = request.files.get("image")
    if not file:
        return jsonify({"error": "No image uploaded"}), 400

    try:
        img_pil = read_image(file)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    img_pil   = resize_img(img_pil)
    w, h      = img_pil.size
    arr_rgba  = np.array(img_pil, dtype=np.uint8)
    alpha_map = arr_rgba[:, :, 3].astype(float) / 255.0
    img_np    = flatten_alpha(img_pil)

    fg_mask = build_foreground_mask(img_np, alpha_map)

    n_colors     = int(request.form.get("n_colors",     16))
    color_tol    = float(request.form.get("color_tol",   8.0))
    merge_thresh = float(request.form.get("merge_thresh", 10.0))

    color_id, n_merged, km_centers, merged_id = quantize_colors(img_np, fg_mask, n_colors, color_tol)
    if n_merged == 0:
        return jsonify({"error": "No foreground pixels found"}), 400

    labels_full, regions_list, region_info_map = build_pixel_regions(color_id, fg_mask, img_np, n_merged)
    adj       = find_adjacency(labels_full)
    edges_out = build_edges(adj, region_info_map, merge_thresh)

    nodes_out = regions_list
    sig_nodes = [n for n in nodes_out if not n["isTiny"] and not n["isBg"]]
    sig_ids   = {n["id"] for n in sig_nodes}
    sig_edges = [e for e in edges_out if e["a"] in sig_ids and e["b"] in sig_ids]

    difficulty = compute_difficulty(sig_nodes, sig_edges)
    label_png  = build_label_png(labels_full, nodes_out, arr_rgba, img_np)
    auto       = suggest_params(img_np, fg_mask)

    return jsonify({
        "width":      w,
        "height":     h,
        "nodes":      nodes_out,
        "edges":      edges_out,
        "difficulty": difficulty,
        "label_png":  label_png,
        "auto":       auto,
    })


if __name__ == "__main__":
    app.run(debug=False, port=5000)