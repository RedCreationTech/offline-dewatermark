"""Candidate dot-lattice detector (wm/dot_lattice.py) — opt-in only.

正例：合成圆点阵（亮纸/深点/红点多覆盖）；
负例：空白页、纯文字页、照片颗粒（无点阵）必须全部拒绝。
候选不接入默认级联与样式锁，仅 Thresholds.experimental_dot_lattice 可触发。
"""
from __future__ import annotations

import random
import unittest

import numpy as np

from wm import dot_lattice
from wm.contract import Thresholds
from wm.synth import apply_watermark, render_clean_page


def _dotted(bg_type="white", period=33, radius=2.5, strength=.35, color=(168, 168, 176)):
    rng = random.Random(7)
    clean = render_clean_page(rng, 156, 0, bg_type=bg_type)
    yy, xx = np.indices(clean.shape[:2])
    dx = (xx + period / 2) % period - period / 2
    dy = (yy + period / 2) % period - period / 2
    alpha = np.clip(radius + .75 - np.hypot(dx, dy), 0, 1).astype(np.float32)
    image = apply_watermark(clean, alpha, np.array(color, np.float32), strength)
    return image


class DotLatticeCandidateTests(unittest.TestCase):
    def test_light_dots_on_white_detected_with_lattice(self):
        mask = dot_lattice.estimate(_dotted("white"), Thresholds())
        self.assertIsNotNone(mask)
        self.assertEqual(mask.lattice, (33, 33))
        self.assertGreater(float(mask.alpha.max()), 0.05)

    def test_dark_dots_on_document_detected(self):
        mask = dot_lattice.estimate(_dotted("document", strength=.7, color=(70, 70, 80)),
                                    Thresholds())
        self.assertIsNotNone(mask)

    def test_red_dots_on_photo_detected(self):
        # 照片底红点：亮度弱信号靠色度通道检出；±1 周期细化（差分对比度
        # 择优）修复相位支撑与真实点阵的错位（2026-11-28 轮）。
        mask = dot_lattice.estimate(_dotted("photo", color=(185, 75, 95)), Thresholds())
        self.assertIsNotNone(mask)
        self.assertEqual(mask.lattice[0], 33)

    def test_blank_page_declined(self):
        page = np.full((600, 500, 3), 245, np.uint8)
        self.assertIsNone(dot_lattice.estimate(page, Thresholds()))

    def test_text_only_page_declined(self):
        import cv2
        page = np.full((1290, 906, 3), 245, np.uint8)
        for y in range(60, 1200, 42):
            cv2.putText(page, "Body text line for negative testing", (40, y),
                        cv2.FONT_HERSHEY_SIMPLEX, .9, (20, 20, 20), 2)
        self.assertIsNone(dot_lattice.estimate(page, Thresholds()))

    def test_photo_grain_without_dots_declined(self):
        rng = np.random.default_rng(3)
        base = render_clean_page(random.Random(11), 156, 0, bg_type="photo")
        grain = np.clip(base.astype(np.float32) + rng.normal(0, 2.5, base.shape), 0, 255)
        self.assertIsNone(dot_lattice.estimate(grain.astype(np.uint8), Thresholds()))


if __name__ == "__main__":
    unittest.main()
