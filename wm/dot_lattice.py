"""Candidate dot-lattice detector: template-matched blob points + point-set lattice fit.

Why a new channel (2026-11-27 dev evidence): the phase-profile period scan in
paper_grid/periodic is confounded on real pages by text rows, chart axes and
photo structure — it locks the wrong period or scores plain text above real
faint dots, so the score gate cannot be lowered. This candidate reverses the
order: detect compact dot-shaped blobs first (Laplacian-of-Gaussian matched
filter, which fires on dots and not on long strokes), then fit the lattice
(period via inter-point distance histogram, phase via weighted clustering)
and only then run the existing physical fits.

Opt-in only (AGENTS candidate rules): runs under an explicit ``dot_grid``
style lock or ``Thresholds.experimental_dot_lattice``; never in the default
cascade.
"""
from __future__ import annotations

import cv2
import numpy as np

from .contract import MaskLayer, MaskSource

# 点径 1.5~3.5px 对应 LoG 尺度（blob 半径 ≈ σ√2）
_SCALES = (1.0, 1.4, 2.0, 2.8)
_MIN_POINTS = 24
# 实测点距范围比预想宽：独立集 24~42px，真实页（04_点阵）可达 72~78px
_PERIOD_RANGE = (7, 96)
_COMB_RANGE = (14, 92)


def _scale_maps(gray: np.ndarray, chroma: np.ndarray, sigma: float) -> np.ndarray:
    """单一尺度的 |LoG| 响应（亮度+色度取大）。σ1.4 匹配点核，
    σ2.8 对宽结构（文字笔画）响应更强——两图之比即各向同性判别量。"""
    k = max(3, int(round(sigma * 6)) | 1)
    best = np.zeros(gray.shape, np.float32)
    for signal in (gray, chroma):
        blur = cv2.GaussianBlur(signal, (k, k), sigma)
        lap = cv2.Laplacian(blur, cv2.CV_32F, ksize=3)
        best = np.maximum(best, np.abs(sigma * sigma * lap))
    return best


def _blob_response(gray: np.ndarray, chroma: np.ndarray) -> np.ndarray:
    """多尺度 |LoG| 响应：暗点与亮点都为正，长笔画/大结构响应弱。
    亮度与色度双通道取最大——彩色（红）点在灰度上弱但色度上强。"""
    best = np.zeros(gray.shape, np.float32)
    for sigma in _SCALES:
        best = np.maximum(best, _scale_maps(gray, chroma, sigma))
    return best


def _candidate_points(resp: np.ndarray):
    """分块 top-K 非极大抑制：低点数阈值 + 每块限量，弱信号的点阵
    也能贡献足够候选；文字杂点交给晶格锁滤除。"""
    med = float(np.median(resp))
    mad = float(np.median(np.abs(resp - med))) + 1e-3
    floor = max(1.8, med + 0.7 * 1.4826 * mad)
    nms = resp >= cv2.dilate(resp, np.ones((3, 3), np.uint8))
    binary = ((resp >= floor) & nms).astype(np.uint8)
    # 分块自适应选取：每块按本块 median+MAD 取阈值（淡点所在安静块
    # 能被选出，文字块只出强峰），每块限量 10，全局限量 1400。
    tile = 96
    max_total = 1600
    h, w = binary.shape
    suppressed = np.zeros_like(binary)
    gmed = float(np.median(resp))
    gmad = float(np.median(np.abs(resp - gmed))) + 1e-3
    gfloor = max(1.8, gmed + 0.7 * 1.4826 * gmad)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            block = binary[y0:y0 + tile, x0:x0 + tile]
            if not block.any():
                continue
            ys, xs = np.nonzero(block)
            vals = resp[y0 + ys, x0 + xs]
            # 块内统计用全部像素的响应（噪声底），不是候选峰自身的值
            tvals = resp[y0:y0 + tile, x0:x0 + tile]
            tmed = float(np.median(tvals))
            tmad = float(np.median(np.abs(tvals - tmed))) + 1e-3
            keep = vals >= max(gfloor, tmed + 1.0 * 1.4826 * tmad)
            ys, xs, vals = ys[keep], xs[keep], vals[keep]
            if len(vals) == 0:
                continue
            order = np.argsort(vals)[::-1][:12]
            suppressed[y0 + ys[order], x0 + xs[order]] = 1
    binary &= suppressed
    ys, xs = np.nonzero(binary)
    if len(ys) > max_total:
        vals = resp[ys, xs]
        keep = np.argsort(vals)[::-1][:max_total]
        ys, xs = ys[keep], xs[keep]
    # NMS 峰值本身就是单像素候选点：直接取值，不再过连通域面积筛
    wts = resp[ys, xs]
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    return pts, wts


def _lock_lattice(pts: np.ndarray, wts: np.ndarray):
    """点对距离直方图锁周期 + 相位聚类。

    峰值按计数（等权）计——文字峰响应强但间距杂乱，等权后点阵的
    近邻计数优势显现；对 Top-N 周期逐一做相位聚类与紧凑性验收，
    第一个全部门通过的周期入选（2×周期等别名因此被淘汰）。"""
    n = len(pts)
    lo, hi = _PERIOD_RANGE
    hist = np.zeros(hi + 2, np.float64)
    for i in range(n):
        d = pts[i + 1:] - pts[i]
        dist = np.hypot(d[:, 0], d[:, 1])
        for dd, jj in zip(dist, range(i + 1, n)):
            r = int(round(float(dd)))
            if lo <= r <= hi:
                hist[r] += 1.0
    if hist[lo:hi + 1].max() <= 0:
        return None
    smooth = np.convolve(hist, np.ones(3) / 3.0, mode="same")
    top = sorted(range(lo, hi + 1), key=lambda r: smooth[r], reverse=True)[:12]
    candidates = sorted(set(top) | {p // 2 for p in top if p // 2 >= lo},
                        key=lambda r: smooth[r], reverse=True)
    for period in candidates:
        locked = _phase_gate(pts, wts, period)
        if locked is not None:
            return locked
        locked = _purified_gate(pts, wts, period)
        if locked is not None:
            return locked
    return None


def _purified_gate(pts: np.ndarray, wts: np.ndarray, period: int):
    """候选点被文字峰稀释时的二遍提纯：以主导相位为中心把候选点
    收缩到环面距离 ≤4 的范围内，用提纯后的点集重建相位支撑再过门。

    淡真实点阵的候选只占少数，一遍门禁会被散落的文字相位卡掉；
    提纯后点阵纯度上升，相位自然聚成单团。对 Top-3 相位中心逐一
    尝试（内容相位可能在计数上压过点阵相位）；提纯点数不足即放弃。"""
    acc = np.zeros((period, period), np.float64)
    for px, py in pts % period:
        acc[int(py) % period, int(px) % period] += 1.0
    if acc.max() <= 0:
        return None
    acc_s = cv2.GaussianBlur(acc, (3, 3), 0) if period >= 3 else acc
    flat = np.argsort(acc_s.ravel())[::-1]
    centers = []
    for idx in flat:
        if len(centers) >= 3:
            break
        cy, cx = divmod(int(idx), period)
        if all(min(abs(cy - y0), period - abs(cy - y0)) > 4
               or min(abs(cx - x0), period - abs(cx - x0)) > 4
               for y0, x0 in centers):
            centers.append((cy, cx))
    ph = pts % period
    for cy, cx in centers:
        dy = (ph[:, 1] - cy + period / 2) % period - period / 2
        dx = (ph[:, 0] - cx + period / 2) % period - period / 2
        near = (dy ** 2 + dx ** 2) <= 16.0
        if int(near.sum()) < 36:
            continue
        got = _phase_gate(pts[near], wts[near], period)
        if got is not None:
            return got
    return None


def _phase_gate(pts: np.ndarray, wts: np.ndarray, period: int):
    acc = np.zeros((period, period), np.float64)
    for px, py in pts % period:
        acc[int(py) % period, int(px) % period] += 1.0
    acc_s = cv2.GaussianBlur(acc, (3, 3), 0) if period >= 3 else acc
    peak = float(acc_s.max())
    if peak <= 0:
        return None
    # 阈值用 median+MAD（对 δ 峰抗差）；mean+std 会被峰自身抬爆
    med = float(np.median(acc_s))
    mad = float(np.median(np.abs(acc_s - med))) + 1e-6
    support = acc_s > max(peak * 0.03, med + 4.0 * 1.4826 * mad)
    ys, xs = np.nonzero(support)
    if len(xs) < 4:
        return None
    span_y, span_x = int(ys.max() - ys.min() + 1), int(xs.max() - xs.min() + 1)
    frac = float(support.mean())
    if not (0.0012 <= frac <= 0.20) or span_x >= 0.7 * period or span_y >= 0.7 * period:
        return None
    # 相位支撑必须在环面上是单一紧致团块：直接在环面（模 period 邻接）
    # 上做连通域统计，最大团块须占 ≥85% 支撑像素。周期锁成 2p 时相位
    # 分裂成两个相当的团块（相位 0 与 p），此处拒绝；角部跨边的单个
    # 团块在环面上正确连成一个，不再被误杀。
    cells = set(zip(ys.tolist(), xs.tolist()))
    seen: set = set()
    best = 0
    for start in cells:
        if start in seen:
            continue
        stack = [start]
        size = 0
        while stack:
            y, x = stack.pop()
            if (y, x) in seen:
                continue
            seen.add((y, x))
            size += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    n = ((y + dy) % period, (x + dx) % period)
                    if n in cells and n not in seen:
                        stack.append(n)
        best = max(best, size)
    if best < 0.85 * len(cells):
        return None
    main_pts = np.array(sorted(cells & seen))
    my, mx = int(np.median(main_pts[:, 0])), int(np.median(main_pts[:, 1]))
    dy = (main_pts[:, 0] - my + period // 2) % period - period // 2
    dx = (main_pts[:, 1] - mx + period // 2) % period - period // 2
    span_y = int(dy.max() - dy.min() + 1)
    span_x = int(dx.max() - dx.min() + 1)
    if span_x >= 0.7 * period or span_y >= 0.7 * period:
        return None
    return period, support, span_x, span_y, float(frac)


def estimate(img: np.ndarray, thr) -> MaskLayer | None:
    h, w = img.shape[:2]
    if min(h, w) < 120:
        return None
    gray = img.astype(np.float32).mean(2)
    chroma = img.astype(np.float32).max(2) - img.astype(np.float32).min(2)
    hp_gray = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 3))
    hp_chroma = np.abs(chroma - cv2.GaussianBlur(chroma, (0, 0), 3))
    resp = _blob_response(gray, chroma)
    pts, wts = _candidate_points(resp)
    free = cv2.erode(gray, np.ones((15, 15), np.uint8)) > 150
    locked = _lock_lattice(pts, wts) if len(pts) >= _MIN_POINTS else None
    if locked is not None:
        found = _refine_and_fit(img, hp_gray, hp_chroma, pts, wts, free,
                                locked[0], locked[1])
        if found is not None:
            return found
    # 梳相关直搜（降级路径）：只在无内容区（纸面）投票——文档/图表页
    # 的文字能量在相位空间同样单极性且体量压过淡点，全局统计必然被淹；
    # 纸面区只剩点阵，统计立刻干净。点阵全页均匀，纸面锁到的周期相位
    # 对全页有效；footprint 仍是全页晶格（含文字区的点也要去除）。
    weight = resp * free
    blur_g = cv2.GaussianBlur(gray, (11, 11), 1.8)
    blur_c = cv2.GaussianBlur(chroma, (11, 11), 1.8)
    signed = (cv2.Laplacian(blur_g, cv2.CV_32F, ksize=3)
              + cv2.Laplacian(blur_c, cv2.CV_32F, ksize=3)) * free
    r14 = _scale_maps(gray, chroma, 1.4)
    yy, xx = np.indices((h, w))
    cand_periods = list(_comb_candidates(weight, signed, limit=4))
    for hint in _blob_period_hints(gray, free):
        if all(abs(hint - q) > 2 for q in cand_periods):
            cand_periods.append(hint)
    options = []
    for p0 in cand_periods:
        for p2 in (p0 - 1, p0, p0 + 1):
            support2 = _blob_phase_support(gray, chroma, free, p2)
            if support2 is None:
                support2 = _signed_support(signed, p2)
            if support2 is None:
                continue
            fp = support2[yy % p2, xx % p2]
            if not 0.002 < float(fp.mean()) < 0.22:
                continue
            fpm = fp & free
            if int(fpm.sum()) < 800:
                continue
            sig = max(float(hp_gray[fp].mean() - hp_gray[~fp].mean()),
                      float(hp_chroma[fp].mean() - hp_chroma[~fp].mean()))
            if sig < 1.5:
                continue
            # 晶格点存在率主排名：真周期每个晶格位置都有点（~1.0），
            # 别名周期只有部分位置压到点（~0.1），以此压制 96/64 类别名
            presence = float((r14[fpm] > 4.0).mean())
            if presence < 0.45:
                continue  # 质量地板：真周期存在率 ~1.0；<0.45 为错位/低质命中（doc031@74=0.29、photo@45=0.36 实测）
            options.append((presence, sig, p2, support2))
    # 按存在率/sig 降序逐个尝试拟合：头名拟合失败时让位次名
    # （doc031 实测：74 存在率略高于真 53 但拟合不上，53 被埋没）
    options.sort(key=lambda o: (o[0], o[1]), reverse=True)
    from . import paper_grid
    pg = paper_grid.estimate(img)
    if pg is not None:
        return pg
    for _, _, period, support in options:
        footprint = support[yy % period, xx % period]
        m = _photo_fit(img, footprint, period, support, free)
        if m is not None:
            return m
    return None


def _blob_phase_support(gray: np.ndarray, chroma: np.ndarray, free: np.ndarray, period: int):
    """用无正文区点状团的实际位置定相位（而非带符号投票——doc031 上
    投票相位偏离真点、存在率仅 0.23 的实测教训）。点团纯化：圆度
    ≥0.45 挡表格线碎段；亮度+色度黑帽取大（图表底色/照片红点的
    灰度黑帽响应弱）。返回以点团相位中心为圆心的紧致 support。"""
    bh_g = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    bh_c = cv2.morphologyEx(chroma, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    bh = np.maximum(bh_g, bh_c)
    # 模板匹配补充：零均值高斯点核的归一化互相关，暗点为负相关取负为正。
    # blackhat 对低于响应下限的弱对比点（charts_015 实测零团块）无响应，
    # 互相关按形状匹配、对幅度不敏感
    k = cv2.getGaussianKernel(7, 1.4)
    tpl = (k @ k.T).astype(np.float32)
    tpl = tpl - tpl.mean()
    tm = -cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
    tm_full = np.zeros(gray.shape, np.float32)
    tm_full[3:-3, 3:-3] = tm
    cand = ((bh > 6) | (tm_full > 0.20)) & free
    num, _, stats, cent = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    pts = [cent[i] for i in range(1, num)
           if 3 <= stats[i, cv2.CC_STAT_AREA] <= 100
           and stats[i, cv2.CC_STAT_WIDTH] <= 14 and stats[i, cv2.CC_STAT_HEIGHT] <= 14
           and stats[i, cv2.CC_STAT_AREA] / float(stats[i, cv2.CC_STAT_WIDTH] * stats[i, cv2.CC_STAT_HEIGHT]) >= 0.45]
    if len(pts) < 30:
        return None
    acc = np.zeros((period, period), np.float32)
    for px, py in np.array(pts) % period:
        acc[int(py) % period, int(px) % period] += 1.0
    acc_s = cv2.GaussianBlur(acc, (3, 3), 0)
    cy, cx = np.unravel_index(int(np.argmax(acc_s)), acc_s.shape)
    yy, xx = np.indices((period, period))
    dy = (yy - cy + period // 2) % period - period // 2
    dx = (xx - cx + period // 2) % period - period // 2
    return (dy ** 2 + dx ** 2) <= 5.0


def _signed_support(signed: np.ndarray, period: int):
    """带符号相位聚类：单极性团块（点核）→ support，双极性/弥散 → None。"""
    h, w = signed.shape
    yy, xx = np.indices((h, w))
    phase = (yy % period) * period + (xx % period)
    acc = np.bincount(phase.ravel(), weights=signed.ravel(),
                      minlength=period * period).reshape(period, period).astype(np.float32)
    acc_s = cv2.GaussianBlur(acc, (3, 3), 0)
    a = np.abs(acc_s)
    med = float(np.median(a))
    peak = float(a.max())
    if peak < med * 1.3:
        return None
    # 阈值从严：带符号相位直方图尾部重，松阈值会让支撑占半页、
    # 被 footprint 占比上限拒掉；0.45 峰值/1.5 中位数保证支撑紧致
    support = a > max(peak * 0.45, med * 1.5)
    cluster = _torus_main_cluster(support, period)
    if cluster is None:
        return None
    size, cells = cluster
    if size < 4 or size > 0.35 * period * period:
        return None
    return support


def _blob_period_hints(gray: np.ndarray, free: np.ndarray, limit: int = 2):
    """无正文区点状连通域的间距直方图给出周期提示（几何证据，与相位
    统计互补——doc031/032 上相位评分把真周期 53 挤出 Top-8 的实测
    教训）。返回按峰值的周期列表。"""
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8))
    cand = (bh > 10) & free
    num, _, stats, cent = cv2.connectedComponentsWithStats(cand.astype(np.uint8), 8)
    pts = [cent[i] for i in range(1, num)
           if 3 <= stats[i, cv2.CC_STAT_AREA] <= 80
           and stats[i, cv2.CC_STAT_WIDTH] <= 10 and stats[i, cv2.CC_STAT_HEIGHT] <= 10]
    if len(pts) < 30:
        return []
    pts = np.array(pts)
    diffs = []
    for axis in (0, 1):
        v = np.sort(pts[:, axis])
        d = np.abs(np.diff(v))
        diffs.append(d[(d >= 18) & (d <= 100)])
    if not diffs:
        return []
    hist, edges = np.histogram(np.concatenate(diffs), bins=np.arange(18, 101, 1))
    top = np.argsort(hist)[::-1][:limit * 2]
    out = []
    for t in top:
        p = int(round(float(edges[t])))
        if hist[t] >= 8 and all(abs(p - q) > 2 for q in out):
            out.append(p)
        if len(out) >= limit:
            break
    return out


def _comb_candidates(weight: np.ndarray, signed: np.ndarray, limit: int = 5):
    """双统计量候选周期（2× 降采样粗扫提速）：带符号（浓度×符号比，
    sign≥0.6 才入榜）与 |高频|浓度各取前列，映射回全分辨率周期后合并
    去重（±2 内只留一个）按联合分数排序返回。粗扫按全分辨率偶数周期
    步进，奇数真周期由细化阶段的 ±1 邻域覆盖。"""
    w2 = weight[::2, ::2]
    s2 = signed[::2, ::2]
    h, w = w2.shape
    yy, xx = np.indices((h, w))
    total_w = float(w2.sum()) + 1e-9
    total_s = float(np.abs(s2).sum()) + 1e-9
    lo = (_COMB_RANGE[0] + 1) // 2
    hi = min(_COMB_RANGE[1] // 2, min(h, w) // 6)
    scored = []
    for ps in range(lo, hi):
        period = ps * 2
        phase = (yy % ps) * ps + (xx % ps)
        e_score = 0.0
        acc = np.bincount(phase.ravel(), weights=w2.ravel(),
                          minlength=ps * ps).reshape(ps, ps).astype(np.float32)
        acc_s = cv2.GaussianBlur(acc, (3, 3), 0)
        med = float(np.median(acc_s))
        mad = float(np.median(np.abs(acc_s - med))) + 1e-6
        peak = float(acc_s.max())
        if peak > med + 6.0 * 1.4826 * mad:
            support = acc_s > max(peak * 0.25, med + 4.0 * 1.4826 * mad)
            cluster = _torus_main_cluster(support, ps)
            if cluster is not None and cluster[0] >= 4:
                ys_c, xs_c = zip(*cluster[1])
                concentration = float(acc_s[list(ys_c), list(xs_c)].sum() / total_w)
                if concentration >= 0.004:
                    e_score = concentration
        s_score = 0.0
        acc2 = np.bincount(phase.ravel(), weights=s2.ravel(),
                           minlength=ps * ps).reshape(ps, ps).astype(np.float32)
        acc2 = cv2.GaussianBlur(acc2, (3, 3), 0)
        a2 = np.abs(acc2)
        med2 = float(np.median(a2))
        peak2 = float(a2.max())
        if peak2 >= med2 * 1.35:
            support2 = a2 > max(peak2 * 0.45, med2 * 1.5)
            cluster2 = _torus_main_cluster(support2, ps)
            if cluster2 is not None and 4 <= cluster2[0] <= 0.35 * ps * ps:
                ys2, xs2 = zip(*cluster2[1])
                mass = float(acc2[list(ys2), list(xs2)].sum())
                ab = float(a2[list(ys2), list(xs2)].sum()) + 1e-9
                if abs(mass) / ab >= 0.6:
                    s_score = abs(mass) / total_s * (abs(mass) / ab)
        if e_score == 0.0 and s_score == 0.0:
            continue
        scored.append((max(s_score, e_score), period))
    scored.sort(reverse=True)
    out = []
    for _, period in scored:
        if len(out) >= limit:
            break
        if all(abs(period - q) > 2 for q in out):
            out.append(period)
    return out


def _refine_and_fit(img, hp_gray, hp_chroma, pts, wts, free, period0, support0):
    """±1 周期细化 × 差分对比度择优 + 拟合。整数周期锁可能有 ±1 偏差，
    导致相位支撑与真实点阵错位（照片红点实测 sig≈0.25 被拒）；在候选
    周期邻域内以「晶格点内外局部对比度差」为准绳重选周期与相位。"""
    h, w = img.shape[:2]
    yy, xx = np.indices((h, w))
    best = None
    for p2 in (period0 - 1, period0, period0 + 1):
        if p2 < _PERIOD_RANGE[0]:
            continue
        got = _phase_gate(pts, wts, p2) or _purified_gate(pts, wts, p2)
        if got is None and p2 == period0:
            got = (p2, support0, 0, 0, float(support0.mean()))
        if got is None:
            continue
        support2 = got[1]
        fp = support2[yy % p2, xx % p2]
        if not 0.002 < float(fp.mean()) < 0.22:
            continue
        sig = max(float(hp_gray[fp].mean() - hp_gray[~fp].mean()),
                  float(hp_chroma[fp].mean() - hp_chroma[~fp].mean()))
        if best is None or sig > best[0]:
            best = (sig, p2, support2)
    if best is None or best[0] < 1.5:
        return None
    _, period, support = best
    footprint = support[yy % period, xx % period]
    # 与既有通道一致：paper_grid 自己能过则直接委托（它带完整闸门）；
    # 否则用锁定晶格走周期拟合（白底/照片通用，不要求纸面对比度）。
    from . import paper_grid
    pg = paper_grid.estimate(img)
    if pg is not None:
        return pg
    return _photo_fit(img, footprint, period, support, free)


def _torus_main_cluster(support: np.ndarray, period: int):
    """环面连通域：返回 (最大团块大小, 团块单元集合) 或 None。"""
    ys, xs = np.nonzero(support)
    if len(xs) < 4:
        return None
    cells = set(zip(ys.tolist(), xs.tolist()))
    seen: set = set()
    best_size, best_cells = 0, None
    for start in cells:
        if start in seen:
            continue
        stack = [start]
        comp = set()
        while stack:
            y, x = stack.pop()
            if (y, x) in seen:
                continue
            seen.add((y, x))
            comp.add((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    n = ((y + dy) % period, (x + dx) % period)
                    if n in cells and n not in seen:
                        stack.append(n)
        if len(comp) > best_size:
            best_size, best_cells = len(comp), comp
    return best_size, best_cells


def _photo_fit(img, footprint, period, phase_support, free):
    # 颜色拟合只在纸面区进行（free 由调用方计算一次复用）：点压正文/
    # 线条时观测色混杂，回归的颜色方差爆掉（实测 std 178~220）
    gray = img.astype(np.float32).mean(2)
    fpc = footprint & free
    if int(fpc.sum()) < 800:
        return None
    # 覆盖率直接统计（对相位偏移鲁棒）：fp∩free 观测亮度 vs 纸面亮度。
    # 用 20 分位而非中位数：部分存在率页面（doc031 实测存在率 0.23）
    # 中位数落在纸面（255）上会把 alpha 打成 0
    obs_lum = float(np.percentile(gray[fpc], 20))
    paper_lum = float(np.percentile(gray[~footprint & free], 85))
    med = float(np.clip(1.0 - obs_lum / max(paper_lum, 1.0), 0.0, 0.9))
    if not (.05 < med < .92):
        return None
    sel = phase_support
    alpha = np.full(sel.shape, med, np.float32) * sel.astype(np.float32)
    paper_rgb = np.percentile(img[~footprint & free], 85, axis=0)
    obs = img[fpc].astype(np.float32)
    dot_est = np.clip((obs - paper_rgb * (1 - med)) / max(med, 0.1), 0, 255)
    dark_dots = dot_est.mean(1) < 0.6 * float(paper_rgb.mean())
    if int(dark_dots.sum()) < 200:
        return None  # 纸面区没有可辨的点（纯文字页/空白页防误检）
    # 方差只在暗色子集（真点）上算：部分存在率页面 dot_est 双峰
    # （点/纸），全量方差必然超标（doc031/032 实测 ~120）
    if float(np.std(dot_est[dark_dots].mean(1))) > 45:
        return None
    colour = [float(np.median(dot_est[dark_dots][:, c])) for c in range(3)]
    if not (-5 <= min(colour) <= 260):
        return None
    yy, xx = np.indices(img.shape[:2])
    return MaskLayer(alpha=alpha[yy % period, xx % period].astype(np.float32),
                     source=MaskSource.PRIOR, confidence=.9,
                     veil_strength=np.zeros(3, np.float32),
                     veil_offset=np.array(colour, np.float32),
                     paper=np.full(img.shape, 255, np.float32),
                     footprint=footprint, lattice=(period, period),
                     repair_mode="periodic_overlay", method="dot_lattice_candidate")
