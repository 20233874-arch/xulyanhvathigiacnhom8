"""Các bộ lọc không gian, mô hình nhiễu và chỉ số đối chiếu ảnh."""

from dataclasses import dataclass
from math import log10
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


PHUONG_PHAP = {
    "noisy": "Ảnh trước lọc",
    "mean": "Trung bình",
    "gaussian": "Gaussian",
    "median": "Trung vị",
    "bilateral": "Song phương",
}
SO_HANG = 192


@dataclass(frozen=True)
class BoLoc:
    kernel: int = 5
    gaussian_sigma: float = 1.1
    bilateral_d: int = 9
    bilateral_range: float = 45.0
    bilateral_space: float = 3.0

    def ap_dung(self, anh):
        co = (self.kernel, self.kernel)
        bien = cv2.BORDER_REPLICATE
        loc = {
            "mean": lambda: cv2.blur(anh, co, borderType=bien),
            "gaussian": lambda: cv2.GaussianBlur(anh, co, self.gaussian_sigma, borderType=bien),
            # medianBlur lặp sẵn điểm ngoài cùng để xử lý biên.
            "median": lambda: cv2.medianBlur(anh, self.kernel),
            "bilateral": lambda: cv2.bilateralFilter(
                anh, self.bilateral_d, self.bilateral_range, self.bilateral_space,
                borderType=bien,
            ),
        }
        ket_qua = {}
        for ma, ham in loc.items():
            dau = perf_counter()
            da_loc = ham()
            ket_qua[ma] = (da_loc, 1000 * (perf_counter() - dau))
        return ket_qua


def doc_anh(duong_dan, xam=None):
    """Đọc ảnh xám hoặc BGR 8 bit từ đường dẫn có thể chứa dấu."""
    che_do = {
        None: cv2.IMREAD_ANYCOLOR, True: cv2.IMREAD_GRAYSCALE, False: cv2.IMREAD_COLOR,
    }[xam]
    du_lieu = Path(duong_dan).read_bytes()
    if not du_lieu:
        raise ValueError("Tệp ảnh rỗng.")
    anh = cv2.imdecode(np.frombuffer(du_lieu, dtype=np.uint8), che_do)
    if anh is None:
        raise ValueError("Tệp hỏng hoặc định dạng ảnh không được hỗ trợ.")
    return anh


def ghi_png(duong_dan, anh):
    thanh_cong, dl = cv2.imencode(".png", anh)
    if not thanh_cong:
        raise OSError("Không thể mã hóa ảnh PNG.")
    Path(duong_dan).write_bytes(dl.tobytes())


def them_nhieu(anh, loai, muc, seed):
    if loai not in ("gaussian", "salt_pepper", "speckle"):
        raise ValueError(f"Loại nhiễu không được hỗ trợ: {loai}")
    rng = np.random.default_rng(seed)
    ket_qua = np.empty_like(anh)
    # Chia theo dải hàng để giới hạn vùng nhớ tạm trên ảnh lớn.
    for y in range(0, anh.shape[0], SO_HANG):
        goc = anh[y:y + SO_HANG]
        if loai == "salt_pepper":
            xac_suat = rng.random(goc.shape[:2])
            dau_ra = goc.copy()
            dau_ra[xac_suat < muc / 2] = 0
            dau_ra[(xac_suat >= muc / 2) & (xac_suat < muc)] = 255
        else:
            n = rng.normal(0, muc, goc.shape)
            dau_ra = goc + n if loai == "gaussian" else goc * (1 + n)
            dau_ra = np.clip(np.rint(dau_ra), 0, 255).astype(np.uint8)
        ket_qua[y:y + len(goc)] = dau_ra
    return ket_qua


def ssim_dai(a, b):
    """Cộng SSIM trên các cửa sổ nằm trọn trong dải ảnh."""
    def trung_binh(img):
        return cv2.GaussianBlur(img, (11, 11), 1.5)

    ma, mb = trung_binh(a), trung_binh(b)
    va = trung_binh(a * a) - ma**2
    vb = trung_binh(b * b) - mb**2
    cov = trung_binh(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)
            / ((ma**2 + mb**2 + c1) * (va + vb + c2)))
    return float(ssim[5:-5, 5:-5].sum())


def tinh_chi_so(goc, anh):
    if goc.shape != anh.shape:
        raise ValueError("Ảnh tham chiếu phải cùng kích thước với ảnh đang xử lý.")
    h, w = anh.shape[:2]
    kenh = 1 if anh.ndim == 2 else anh.shape[2]
    tong_binh_phuong = 0.0
    for i in range(0, h, SO_HANG):
        hang = slice(i, i + SO_HANG)
        sai_so = np.subtract(goc[hang], anh[hang], dtype=np.float64)
        tong_binh_phuong += float(np.square(sai_so, out=sai_so).sum())
    mse = tong_binh_phuong / anh.size
    psnr = 10 * log10(255**2 / mse) if mse else float("inf")
    ssim = None
    if min(h, w) >= 11:
        tong_ssim = 0.0
        for dau in range(5, h - 5, SO_HANG):
            cuoi = min(dau + SO_HANG, h - 5)
            hang = slice(dau - 5, cuoi + 5)
            tong_ssim += ssim_dai(goc[hang].astype(float), anh[hang].astype(float))
        ssim = tong_ssim / ((h - 10) * (w - 10) * kenh)
    return mse, psnr, ssim


@dataclass
class KetQua:
    anh: np.ndarray
    ms: float | None
    mse: float | None
    psnr: float | None
    ssim: float | None


def xu_ly(base, tham_chieu, bo_loc, mo_phong):
    if mo_phong is None:
        anh_nhieu = base
    else:
        anh_nhieu = them_nhieu(base, *mo_phong)
        tham_chieu = base
    ket_qua = {}
    for ma, (anh, ms) in {"noisy": (anh_nhieu, None), **bo_loc.ap_dung(anh_nhieu)}.items():
        chi_so = tinh_chi_so(tham_chieu, anh) if tham_chieu is not None else (None,) * 3
        ket_qua[ma] = KetQua(anh, ms, *chi_so)
    return ket_qua, tham_chieu
