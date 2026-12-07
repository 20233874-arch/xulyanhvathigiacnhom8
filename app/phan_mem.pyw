"""Giao diện desktop để thử, so sánh và xuất kết quả khử nhiễu ảnh."""

import csv
import ctypes
import math
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from xu_ly_anh import BoLoc, PHUONG_PHAP, doc_anh, ghi_png, xu_ly


APP = Path(__file__).resolve().parent
NEN = "#edf3f3"
TRANG = "#ffffff"
MUC = "#152e33"
PHU = "#466169"
DAM = "#102b30"
NGOC = "#006c65"
VIEN = "#d5e1e1"
VUOT = "#182e35"

CHE_DO = ("Lọc ảnh có sẵn", "Tạo nhiễu thử")
NHIEU = {
    "Gaussian": ("gaussian", "18", "Độ lệch chuẩn σ"),
    "Muối tiêu": ("salt_pepper", "8", "Mật độ nhiễu (%)"),
    "Speckle": ("speckle", "0,18", "Độ lệch chuẩn σ"),
}
KIEU_TEP = [
    ("Tệp ảnh", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"),
    ("Tất cả tệp", "*.*"),
]


def nhan(cha, text=None, *, bien=None, co=10, dam=False, nen=TRANG, mau=MUC, **kw):
    font = ("Segoe UI Semibold" if dam else "Segoe UI", co)
    return tk.Label(
        cha, text=text or "", textvariable=bien, bg=nen, fg=mau, font=font,
        borderwidth=0, **kw,
    )


def dinh_dang(so, chu_so):
    if so is None:
        return "—"
    if math.isinf(so):
        return "∞"
    return f"{so:.{chu_so}f}".replace(".", ",")


def so_thap_phan(s, ten, thap, cao):
    try:
        x = float(s.strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{ten} phải là một số.") from None
    if not math.isfinite(x) or not thap <= x <= cao:
        raise ValueError(f"{ten} phải nằm trong khoảng {thap:g}–{cao:g}.")
    return x


MAU_BIEU_DO = {
    "Gaussian": "#204f70",
    "Muối tiêu": "#56a8d7",
    "Speckle": "#00796b",
}
MUC_NHIEU_GAUSSIAN = (10, 20, 35, 50)
MAU_DUONG = {
    "noisy": ("Ảnh trước lọc", "#969696"),
    "mean": ("Trung bình", "#e56a63"),
    "gaussian": ("Gaussian", "#204f70"),
    "median": ("Trung vị", "#e89a45"),
    "bilateral": ("Song phương", "#00796b"),
}


def tinh_bieu_do(anh_goc, bo_loc, seed):
    ket_qua_cot = {}
    for ten in MAU_BIEU_DO:
        ma, muc, _ = NHIEU[ten]
        muc = float(muc.replace(",", "."))
        if ma == "salt_pepper":
            muc /= 100
        ket_qua_cot[ten] = xu_ly(anh_goc, None, bo_loc, (ma, muc, seed))[0]

    ket_qua_duong = {ma: {} for ma in MAU_DUONG}
    for muc in MUC_NHIEU_GAUSSIAN:
        ket_qua_muc = xu_ly(
            anh_goc, None, bo_loc, ("gaussian", float(muc), seed)
        )[0]
        for ma in MAU_DUONG:
            ket_qua_duong[ma][muc] = ket_qua_muc[ma]
    return {"loai_nhieu": ket_qua_cot, "muc_gaussian": ket_qua_duong}


def ve_bieu_do(canvas, ket_qua, chi_so):
    canvas.delete("all")
    rong = max(1, canvas.winfo_width())
    cao = max(1, canvas.winfo_height())
    tieu_de = (
        "So sánh PSNR (cao hơn là tốt hơn)"
        if chi_so == "psnr" else "So sánh SSIM (gần 1,0 là tốt hơn)"
    )
    canvas.create_text(
        rong / 2, 18, text=tieu_de, fill=MUC, font=("Segoe UI Semibold", 11)
    )

    for i, (ten, mau) in enumerate(MAU_BIEU_DO.items()):
        x = rong * (i + 0.5) / len(MAU_BIEU_DO)
        canvas.create_rectangle(x - 64, 34, x - 52, 46, fill=mau, outline=mau)
        muc = NHIEU[ten][1]
        nhan_nhieu = f"{ten} ({'σ=' + muc if ten != 'Muối tiêu' else muc + '%'})"
        canvas.create_text(x - 46, 40, text=nhan_nhieu, anchor="w", fill=MUC,
                           font=("Segoe UI", 8))

    ma_phuong_phap = tuple(PHUONG_PHAP)
    gia_tri = [
        getattr(ket_qua[ten][ma], chi_so)
        for ten in MAU_BIEU_DO
        for ma in ma_phuong_phap
    ]
    huu_han = [so for so in gia_tri if so is not None and math.isfinite(so)]
    if not huu_han and chi_so == "ssim":
        ghi_chu = "Không thể tính SSIM: ảnh cần có kích thước tối thiểu 11 × 11 px."
        canvas.create_text(rong / 2, cao / 2, text=ghi_chu, fill=PHU,
                           width=max(1, rong - 40), font=("Segoe UI", 10))
        return

    if chi_so == "ssim":
        buoc = 0.2
        min_y = min(0, math.floor(min(huu_han) / buoc) * buoc)
        max_y = max(buoc, math.ceil(max(huu_han) / buoc) * buoc)
    elif huu_han:
        buoc = 5
        min_y = min(0, math.floor(min(huu_han) / buoc) * buoc)
        max_y = max(buoc, math.ceil(max(huu_han) / buoc) * buoc)
    else:
        min_y, max_y, buoc = 0, 1, 1
    if max_y == min_y:
        max_y += buoc

    trai, phai, tren, duoi = 54, rong - 14, 62, cao - 61
    plot_rong = max(1, phai - trai)
    plot_cao = max(1, duoi - tren)
    y_khong = duoi - (0 - min_y) / (max_y - min_y) * plot_cao
    for i in range(6):
        y_val = min_y + (max_y - min_y) * i / 5
        y = duoi - plot_cao * i / 5
        canvas.create_line(trai, y, phai, y, fill="#dbe5e5")
        nhan_truc = f"{y_val:.1f}" if chi_so == "ssim" else f"{y_val:.0f}"
        canvas.create_text(trai - 7, y, text=nhan_truc, anchor="e",
                           fill=PHU, font=("Segoe UI", 8))

    nhan_cot = ("Trước lọc", "Trung bình", "Gaussian", "Trung vị", "Song phương")
    do_rong_nhom = plot_rong / len(ma_phuong_phap)
    do_rong_cot = min(22, do_rong_nhom * 0.19)
    khe = max(2, do_rong_cot * 0.12)
    tong_rong = len(MAU_BIEU_DO) * do_rong_cot + (len(MAU_BIEU_DO) - 1) * khe
    for i, (ma, ten_cot) in enumerate(zip(ma_phuong_phap, nhan_cot)):
        tam = trai + (i + 0.5) * do_rong_nhom
        bat_dau = tam - tong_rong / 2
        for j, (ten, mau) in enumerate(MAU_BIEU_DO.items()):
            so = getattr(ket_qua[ten][ma], chi_so)
            if so is None:
                continue
            so_ve = min(max(so, min_y), max_y) if math.isfinite(so) else max_y
            y_gia_tri = duoi - (so_ve - min_y) / (max_y - min_y) * plot_cao
            x0 = bat_dau + j * (do_rong_cot + khe)
            canvas.create_rectangle(x0, min(y_gia_tri, y_khong), x0 + do_rong_cot,
                                    max(y_gia_tri, y_khong),
                                    fill=mau, outline=mau)
            if not math.isfinite(so):
                canvas.create_text(x0 + do_rong_cot / 2, max(tren + 7, y_gia_tri - 8),
                                   text="∞", fill=MUC, font=("Segoe UI", 8))
        canvas.create_text(tam, duoi + 21, text=ten_cot, fill=MUC,
                           font=("Segoe UI", 8))
    canvas.create_line(trai, tren, trai, duoi, fill=PHU)
    canvas.create_line(trai, duoi, phai, duoi, fill=PHU)


def ve_bieu_do_duong(canvas, ket_qua, chi_so):
    canvas.delete("all")
    rong = max(1, canvas.winfo_width())
    cao = max(1, canvas.winfo_height())
    tieu_de = (
        "Biến thiên PSNR theo mức nhiễu Gaussian σ"
        if chi_so == "psnr" else "Biến thiên SSIM theo mức nhiễu Gaussian σ"
    )
    canvas.create_text(
        rong / 2, 18, text=tieu_de, fill=MUC, font=("Segoe UI Semibold", 11)
    )

    ma_phuong_phap = tuple(MAU_DUONG)
    gia_tri = [
        getattr(ket_qua[ma][muc], chi_so)
        for ma in ma_phuong_phap
        for muc in MUC_NHIEU_GAUSSIAN
    ]
    huu_han = [so for so in gia_tri if so is not None and math.isfinite(so)]
    if not huu_han:
        canvas.create_text(
            rong / 2, cao / 2,
            text="Không thể tính chỉ số cho ảnh này.",
            fill=PHU, font=("Segoe UI", 10),
        )
        return

    if chi_so == "ssim":
        min_y = max(0, math.floor(min(huu_han) * 10) / 10 - 0.1)
        max_y = min(1, math.ceil(max(huu_han) * 10) / 10 + 0.1)
        buoc = 0.1
    else:
        min_y = max(0, math.floor(min(huu_han) / 5) * 5 - 2.5)
        max_y = math.ceil(max(huu_han) / 5) * 5 + 2.5
        buoc = 5
    if max_y <= min_y:
        max_y = min_y + buoc

    trai, phai, tren, duoi = 54, rong - 16, 86, cao - 61
    plot_rong = max(1, phai - trai)
    plot_cao = max(1, duoi - tren)
    so_vach = max(1, round((max_y - min_y) / buoc))
    for i in range(so_vach + 1):
        y_val = min_y + (max_y - min_y) * i / so_vach
        y = duoi - plot_cao * i / so_vach
        canvas.create_line(trai, y, phai, y, fill="#dbe5e5")
        nhan_truc = f"{y_val:.1f}" if chi_so == "ssim" else f"{y_val:.0f}"
        canvas.create_text(
            trai - 7, y, text=nhan_truc, anchor="e",
            fill=PHU, font=("Segoe UI", 8),
        )

    vi_tri_x = {
        muc: trai + i * plot_rong / max(1, len(MUC_NHIEU_GAUSSIAN) - 1)
        for i, muc in enumerate(MUC_NHIEU_GAUSSIAN)
    }
    for muc, x in vi_tri_x.items():
        canvas.create_line(x, duoi, x, duoi + 5, fill=PHU)
        canvas.create_text(
            x, duoi + 12, text=str(muc), fill=PHU, font=("Segoe UI", 8)
        )

    for ma in ma_phuong_phap:
        ten, mau = MAU_DUONG[ma]
        diem = []
        for muc in MUC_NHIEU_GAUSSIAN:
            so = getattr(ket_qua[ma][muc], chi_so)
            if so is None or not math.isfinite(so):
                continue
            so_ve = min(max(so, min_y), max_y)
            x = vi_tri_x[muc]
            y = duoi - (so_ve - min_y) / (max_y - min_y) * plot_cao
            diem.append((x, y))
        if len(diem) >= 2:
            toa_do = [toa_do for diem_tung in diem for toa_do in diem_tung]
            canvas.create_line(*toa_do, fill=mau, width=2)
        for x, y in diem:
            canvas.create_oval(
                x - 3, y - 3, x + 3, y + 3, fill=mau, outline=mau
            )

    for i, ma in enumerate(ma_phuong_phap):
        ten, mau = MAU_DUONG[ma]
        hang, cot = divmod(i, 3)
        x = rong * (cot + 0.5) / 3
        y = 44 + hang * 18
        canvas.create_line(x - 42, y, x - 26, y, fill=mau, width=2)
        canvas.create_oval(x - 37, y - 3, x - 31, y + 3, fill=mau, outline=mau)
        canvas.create_text(
            x - 21, y, text=ten, anchor="w", fill=MUC, font=("Segoe UI", 8)
        )

    canvas.create_text(
        rong / 2, duoi + 38, text="Độ lệch chuẩn nhiễu σ",
        fill=MUC, font=("Segoe UI", 8),
    )
    canvas.create_line(trai, tren, trai, duoi, fill=PHU)
    canvas.create_line(trai, duoi, phai, duoi, fill=PHU)


class UngDung:
    def __init__(self, root, *, tu_chay_mau=True):
        self.root = root
        self.root.title("Khử nhiễu ảnh")
        self.root.configure(bg=NEN)
        if (APP / "bieu_tuong.ico").exists():
            self.root.iconbitmap(default=str(APP / "bieu_tuong.ico"))
        w = min(1280, root.winfo_screenwidth() - 36)
        h = min(830, root.winfo_screenheight() - 78)
        self.root.geometry(f"{w}x{h}")
        self.root.minsize(960, 610)
        self.root.protocol("WM_DELETE_WINDOW", self.dong)

        self.anh = None
        self.tham_chieu = None
        self.tham_chieu_ket_qua = None
        self.ket_qua = {}
        self.nguon = None
        self.ma = "gaussian"
        self.tam_nhin = (0.5, 0.5)
        self.keo = None
        self.hen_ve = None
        self.dang_chay = False
        self.muc_thay_doi = False
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.tham_so_them = (1.1, 9, 45.0, 3.0)
        self.che_do = tk.StringVar(value=CHE_DO[0])
        self.nhieu = tk.StringVar(value="Gaussian")
        self.muc = tk.StringVar(value=NHIEU["Gaussian"][1])
        self.ten_muc = tk.StringVar(value=NHIEU["Gaussian"][2])
        self.seed = tk.StringVar(value="42")
        self.kernel = tk.StringVar(value="5 × 5")
        self.doi_chieu = tk.StringVar(value="Thêm ảnh tham chiếu…")
        self.thong_tin = tk.StringVar(value="Chưa mở ảnh")
        self.ghi_chu = tk.StringVar(value="Mở ảnh hoặc dùng ảnh mẫu để bắt đầu.")
        self.ten_truoc = tk.StringVar(value="Trước lọc")
        self.ten_sau = tk.StringVar(value="Sau lọc")
        self.thong_tin_diem = tk.StringVar(value="Thêm ảnh tham chiếu để đo chất lượng phục hồi.")
        self.xem_goc = tk.BooleanVar(value=False)
        self.zoom = tk.StringVar(value="Vừa khung")
        self._kieu()
        self._giao_dien()
        self._doi_che_do()
        self._nut_sau()
        for bien in (self.che_do, self.nhieu, self.muc, self.seed, self.kernel):
            bien.trace_add("write", self._doi_tham_so)
        self.root.bind("<Control-o>", lambda _e: self.mo_anh())
        self.root.bind("<Control-s>", lambda _e: self.luu_anh())
        self.root.bind("<F5>", lambda _e: self.chay())
        if tu_chay_mau:
            self.root.after_idle(self.mo_mau)

    def _kieu(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure(".", font=("Segoe UI", 10), foreground=MUC)
        st.configure("TButton", padding=(10, 6), background=TRANG, foreground=MUC,
                     bordercolor=VIEN, lightcolor=TRANG, darkcolor=TRANG,
                     focuscolor=NGOC)
        st.map("TButton", background=[("disabled", "#eff3f3"), ("active", "#e2efec")],
               foreground=[("disabled", "#66787a")])
        st.configure("Accent.TButton", padding=(12, 8), background=NGOC, foreground=TRANG,
                     bordercolor=NGOC, font=("Segoe UI Semibold", 10),
                     lightcolor=NGOC, darkcolor=NGOC, focuscolor=TRANG)
        st.map("Accent.TButton", background=[("disabled", "#dde9e8"), ("active", "#00554e")],
               foreground=[("disabled", "#597176")])
        st.configure("TEntry", padding=5, fieldbackground=TRANG, bordercolor=VIEN)
        st.configure("TCombobox", padding=4, fieldbackground=TRANG,
                     background=TRANG, bordercolor=VIEN, arrowcolor=PHU)
        st.map("TCombobox", fieldbackground=[("readonly", TRANG)],
               selectbackground=[("readonly", TRANG)], selectforeground=[("readonly", MUC)])
        st.configure("TCheckbutton", background=NEN)
        st.map("TCheckbutton", background=[("active", NEN)], foreground=[("disabled", "#66787a")])
        st.configure("Treeview", rowheight=23, background=TRANG, fieldbackground=TRANG,
                     borderwidth=0, foreground=MUC)
        st.configure("Treeview.Heading", padding=(8, 5), background="#e4eeed",
                     relief="flat", foreground=MUC, font=("Segoe UI Semibold", 9))
        st.map("Treeview", background=[("selected", NGOC)], foreground=[("selected", TRANG)])
        st.configure("Horizontal.TProgressbar", background=NGOC, troughcolor="#dce9e8",
                     bordercolor=NEN, lightcolor=NGOC, darkcolor=NGOC)

    def _giao_dien(self):
        header = tk.Frame(self.root, bg=DAM, padx=19, pady=11)
        header.pack(fill="x")
        self.nut_mo = ttk.Button(header, text="Mở ảnh…", command=self.mo_anh, style="Accent.TButton")
        self.nut_mo.pack(side="right")
        self.nut_mau = ttk.Button(header, text="Ảnh mẫu", command=self.mo_mau)
        self.nut_mau.pack(side="right", padx=(0, 8))
        nhan(header, "Khử nhiễu ảnh", co=20, dam=True, nen=DAM, mau=TRANG).pack(side="left")
        nhan(header, bien=self.thong_tin, co=10, nen=DAM, mau="#c2dcda").pack(side="left", padx=20)

        than = tk.Frame(self.root, bg=NEN)
        than.pack(fill="both", expand=True, padx=15, pady=(12, 6))
        than.grid_columnconfigure(1, weight=1)
        than.grid_rowconfigure(0, weight=1)
        trai = tk.Frame(than, width=258, bg=TRANG, highlightthickness=1, highlightbackground=VIEN)
        trai.grid(row=0, column=0, sticky="ns", padx=(0, 11))
        trai.pack_propagate(False)
        trai = tk.Frame(trai, bg=TRANG, padx=13, pady=10)
        trai.pack(fill="both", expand=True)
        self._dieu_khien(trai)
        phai = tk.Frame(than, bg=NEN)
        phai.grid(row=0, column=1, sticky="nsew")
        phai.grid_rowconfigure(1, weight=1)
        phai.grid_columnconfigure(0, weight=1)
        self._vung_anh(phai)
        self._bang_ket_qua(phai)

        cuoi = tk.Frame(self.root, bg=NEN, padx=16, pady=3)
        cuoi.pack(fill="x")
        self.tien_do = ttk.Progressbar(cuoi, mode="indeterminate", length=112)
        nhan(cuoi, bien=self.ghi_chu, nen=NEN, mau=PHU, anchor="w").pack(side="left", fill="x", expand=True)

    def _dieu_khien(self, trai):
        nhan(trai, "Thiết lập xử lý", co=15, dam=True).pack(anchor="w", pady=(0, 7))
        nhan(trai, "Chế độ", dam=True).pack(anchor="w")
        cb = ttk.Combobox(trai, textvariable=self.che_do, values=CHE_DO, state="readonly")
        cb.pack(fill="x", pady=(2, 8))
        cb.bind("<<ComboboxSelected>>", self._doi_che_do)
        self.khoi_che_do = tk.Frame(trai, bg=TRANG)
        self.khoi_che_do.pack(fill="x")
        self.khoi_nhieu = tk.Frame(self.khoi_che_do, bg=TRANG)
        nhan(self.khoi_nhieu, "Loại nhiễu", dam=True).pack(anchor="w")
        cb = ttk.Combobox(self.khoi_nhieu, textvariable=self.nhieu, values=list(NHIEU), state="readonly")
        cb.pack(fill="x", pady=(2, 6))
        cb.bind("<<ComboboxSelected>>", self._chon_nhieu)
        hai_phan = tk.Frame(self.khoi_nhieu, bg=TRANG)
        hai_phan.pack(fill="x")
        hai_phan.grid_columnconfigure(0, weight=1)
        nhan(hai_phan, bien=self.ten_muc, co=9, dam=True).grid(row=0, column=0, sticky="w")
        nhan(hai_phan, "Seed", co=9, dam=True).grid(row=0, column=1, sticky="w", padx=(7, 0))
        ttk.Entry(hai_phan, textvariable=self.muc, width=10).grid(row=1, column=0, sticky="ew", pady=(2, 0))
        ttk.Entry(hai_phan, textvariable=self.seed, width=6).grid(row=1, column=1, padx=(7, 0), pady=(2, 0))
        self.khoi_tham_chieu = tk.Frame(self.khoi_che_do, bg=TRANG)
        nhan(self.khoi_tham_chieu, "Đo với ảnh sạch cùng kích thước", co=9, mau=PHU).pack(anchor="w")
        self.nut_tham_chieu = ttk.Button(
            self.khoi_tham_chieu, textvariable=self.doi_chieu, command=self.mo_tham_chieu
        )
        self.nut_tham_chieu.pack(fill="x", pady=(4, 0))
        self.nut_bo = ttk.Button(self.khoi_tham_chieu, text="Bỏ ảnh tham chiếu", command=self.bo_tham_chieu)
        ttk.Separator(trai).pack(fill="x", pady=9)
        nhan(trai, "Cửa sổ lọc", dam=True).pack(anchor="w")
        cag = tk.Frame(trai, bg=TRANG)
        cag.pack(fill="x", pady=(3, 3))
        ttk.Combobox(
            cag, textvariable=self.kernel, values=[f"{k} × {k}" for k in (3, 5, 7, 9, 11, 13, 15)],
            state="readonly", width=7,
        ).pack(side="left")
        self.nut_them = ttk.Button(cag, text="Nâng cao…", command=self.nang_cao)
        self.nut_them.pack(side="right")
        nhan(trai, "Trung bình · Gaussian · Trung vị", co=9, mau=PHU).pack(anchor="w")
        self.nut_chay = ttk.Button(trai, text="Chạy 4 bộ lọc", style="Accent.TButton", command=self.chay)
        self.nut_chay.pack(fill="x", pady=(11, 4))

    def _vung_anh(self, phai):
        tach = tk.Frame(phai, bg=NEN)
        tach.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        nhan(tach, "So sánh ảnh", co=15, dam=True, nen=NEN).pack(side="left")
        cb = ttk.Combobox(tach, textvariable=self.zoom, state="readonly", width=12,
                          values=("Vừa khung", "100%"))
        cb.pack(side="right")
        cb.bind("<<ComboboxSelected>>", lambda _e: self._hen_ve())
        self.nut_xem = ttk.Checkbutton(
            tach, variable=self.xem_goc, text="Xem ảnh gốc", command=self._hen_ve
        )
        self.nut_xem.pack(side="right", padx=(0, 12))

        khung = tk.Frame(phai, bg=NEN)
        khung.grid(row=1, column=0, sticky="nsew")
        khung.grid_rowconfigure(0, weight=1)
        self.canvas = []
        for i, tieude in enumerate((self.ten_truoc, self.ten_sau)):
            khung.grid_columnconfigure(i, weight=1, uniform="panel")
            panel = tk.Frame(khung, bg=TRANG, highlightthickness=1, highlightbackground=VIEN)
            panel.grid(row=0, column=i, sticky="nsew", padx=(0, 4) if i == 0 else (4, 0))
            nhan(panel, bien=tieude, co=10, dam=True, anchor="w", padx=10).pack(fill="x", pady=4)
            canvas = tk.Canvas(panel, bg=VUOT, width=230, height=160, highlightthickness=0)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", lambda _e: self._hen_ve())
            canvas.bind("<ButtonPress-1>", self._bat_dau_keo)
            canvas.bind("<B1-Motion>", self._keo)
            self.canvas.append(canvas)

    def _bang_ket_qua(self, phai):
        panel = tk.Frame(phai, bg=TRANG, padx=8, pady=5, highlightthickness=1, highlightbackground=VIEN)
        panel.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        bar = tk.Frame(panel, bg=TRANG)
        bar.pack(fill="x", pady=(0, 4))
        nhan(bar, "Kết quả lọc", co=13, dam=True).pack(side="left")
        self.nut_luu = ttk.Button(bar, text="Lưu ảnh PNG…", style="Accent.TButton", command=self.luu_anh)
        self.nut_luu.pack(side="right")
        self.nut_csv = ttk.Button(bar, text="Xuất CSV…", command=self.xuat_csv)
        self.nut_csv.pack(side="right", padx=(0, 7))
        self.nut_bieu_do = ttk.Button(
            bar, text="So sánh nhiễu…", command=self.mo_bieu_do
        )
        self.nut_bieu_do.pack(side="right", padx=(0, 7))
        cot = ("method", "psnr", "ssim", "mse", "ms")
        self.bang = ttk.Treeview(panel, columns=cot, show="headings", height=5, selectmode="browse")
        for i, (ma, ten) in enumerate(zip(cot, ("Bộ lọc", "PSNR (dB)", "SSIM", "MSE", "Thời gian (ms)"))):
            vi_tri = "w" if i == 0 else "center"
            self.bang.heading(ma, text=ten, anchor=vi_tri)
            self.bang.column(ma, width=159 if i == 0 else 98, minwidth=76, anchor=vi_tri)
        self.bang.tag_configure("alt", background="#f0f6f5")
        for i, (ma, ten) in enumerate(PHUONG_PHAP.items()):
            self.bang.insert("", "end", iid=ma, values=(ten, "—", "—", "—", "—"),
                             tags=("alt",) if i % 2 == 0 else ())
        self.bang.bind("<<TreeviewSelect>>", self._chon_dong)
        self.bang.pack(fill="x")
        nhan(panel, bien=self.thong_tin_diem, co=9, mau=PHU, anchor="w").pack(fill="x", pady=(3, 0))

    def _doi_che_do(self, _e=None):
        self.khoi_tham_chieu.pack_forget()
        self.khoi_nhieu.pack_forget()
        if self.che_do.get() == CHE_DO[1]:
            self.khoi_nhieu.pack(fill="x")
        else:
            self.khoi_tham_chieu.pack(fill="x")
        self._nut_sau()

    def _chon_nhieu(self, _e=None):
        _, muc, ten = NHIEU[self.nhieu.get()]
        self.ten_muc.set(ten)
        self.muc.set(muc)

    def _doi_tham_so(self, *_):
        if self.ket_qua or self.dang_chay:
            self.muc_thay_doi = True
            if not self.dang_chay:
                self.ghi_chu.set("Thiết lập đã đổi. Chạy lại để cập nhật kết quả.")

    def _nut_sau(self):
        if not hasattr(self, "nut_csv"):
            return
        co_anh_goc = (
            self.anh is not None
            and (self.che_do.get() == CHE_DO[1] or self.tham_chieu is not None)
        )
        for nut, mo in (
            (self.nut_mo, not self.dang_chay), (self.nut_mau, not self.dang_chay),
            (self.nut_chay, self.anh is not None and not self.dang_chay),
            (self.nut_tham_chieu, self.anh is not None and not self.dang_chay),
            (self.nut_bo, not self.dang_chay), (self.nut_them, not self.dang_chay),
            (self.nut_bieu_do, co_anh_goc and not self.dang_chay),
            (self.nut_csv, bool(self.ket_qua) and not self.dang_chay),
            (self.nut_luu, bool(self.ket_qua) and not self.dang_chay),
            (self.nut_xem, self.tham_chieu_ket_qua is not None),
        ):
            nut.state(["!disabled"] if mo else ["disabled"])

    def _doc(self, path, xam=None):
        try:
            return doc_anh(path, xam)
        except (ValueError, OSError, cv2.error) as err:
            messagebox.showerror("Không mở được ảnh", str(err), parent=self.root)
            return None

    def _dat_anh(self, img, path, mau=False):
        self.anh, self.nguon = img, Path(path)
        self.tham_chieu = self.tham_chieu_ket_qua = None
        self._ten_tham_chieu(None)
        self.ket_qua = {}
        self.xem_goc.set(False)
        tu = "Grace Hopper (ảnh mẫu)" if mau else self.nguon.name
        if len(tu) > 36:
            tu = tu[:33] + "…"
        h, w = img.shape[:2]
        self.thong_tin.set(f"{tu}  ·  {w} × {h} px")
        self.ghi_chu.set("Ảnh đã mở. Chọn chế độ và chạy bộ lọc.")
        self.thong_tin_diem.set("Chọn một dòng kết quả để xem ảnh tương ứng.")
        self.tam_nhin = (0.5, 0.5)
        self._cap_nhat_bang()
        self._nut_sau()
        self._hen_ve()

    def mo_anh(self):
        if self.dang_chay:
            return
        ten = filedialog.askopenfilename(title="Mở ảnh", filetypes=KIEU_TEP, parent=self.root)
        if ten:
            img = self._doc(ten)
            if img is not None:
                self._dat_anh(img, ten)
                self.che_do.set(CHE_DO[0])
                self._doi_che_do()

    def mo_mau(self):
        if self.dang_chay:
            return
        ten = APP / "anh_mau" / "grace_hopper.jpg"
        img = self._doc(ten)
        if img is not None:
            self._dat_anh(img, ten, mau=True)
            self.che_do.set(CHE_DO[1])
            self.nhieu.set("Gaussian")
            self._chon_nhieu()
            self._doi_che_do()
            self.chay()

    def _ten_tham_chieu(self, file):
        self.nut_bo.pack_forget()
        if file:
            ten = Path(file).name
            self.doi_chieu.set((ten[:22] + "…") if len(ten) > 23 else ten)
            self.nut_bo.pack(fill="x", pady=(3, 0))
        else:
            self.doi_chieu.set("Thêm ảnh tham chiếu…")

    def mo_tham_chieu(self):
        if self.anh is None or self.dang_chay:
            return
        ten = filedialog.askopenfilename(title="Mở ảnh sạch đã căn chỉnh", filetypes=KIEU_TEP, parent=self.root)
        if not ten:
            return
        goc = self._doc(ten, xam=self.anh.ndim == 2)
        if goc is not None:
            if goc.shape != self.anh.shape:
                messagebox.showerror("Kích thước ảnh", "Ảnh tham chiếu phải cùng kích thước với ảnh đang xử lý.",
                                     parent=self.root)
                return
            self.tham_chieu = goc
            self._ten_tham_chieu(ten)
            self._doi_tham_so()
            self._nut_sau()
            self.ghi_chu.set("Đã chọn ảnh sạch. Chạy bộ lọc để tính chỉ số đối chiếu.")

    def bo_tham_chieu(self):
        self.tham_chieu = None
        self._ten_tham_chieu(None)
        self._doi_tham_so()
        self._nut_sau()

    def nang_cao(self):
        modal = tk.Toplevel(self.root, padx=15, pady=12, bg=TRANG)
        modal.title("Tham số bộ lọc")
        modal.transient(self.root)
        modal.resizable(False, False)
        entries = []
        for i, (ten, giatri) in enumerate(zip(
            ("Gaussian · σ không gian", "Song phương · Đường kính (px)",
             "Song phương · σ màu", "Song phương · σ không gian"), self.tham_so_them,
        )):
            nhan(modal, ten, anchor="w").grid(row=i, column=0, padx=(0, 10), pady=4, sticky="w")
            dia = ttk.Entry(modal, width=9)
            dia.insert(0, str(giatri))
            dia.grid(row=i, column=1, pady=4)
            entries.append(dia)

        def ap_dung():
            try:
                g = so_thap_phan(entries[0].get(), "σ Gaussian", 0.01, 100)
                b = so_thap_phan(entries[1].get(), "Đường kính", 3, 31)
                if not b.is_integer() or int(b) % 2 != 1:
                    raise ValueError("Đường kính lọc song phương phải là số nguyên lẻ.")
                r = so_thap_phan(entries[2].get(), "σ màu", 0.01, 1000)
                s = so_thap_phan(entries[3].get(), "σ không gian", 0.01, 100)
            except ValueError as err:
                messagebox.showerror("Tham số chưa hợp lệ", str(err), parent=modal)
                return
            self.tham_so_them = (g, int(b), r, s)
            self._doi_tham_so()
            modal.destroy()

        ttk.Button(modal, text="Áp dụng", style="Accent.TButton", command=ap_dung).grid(
            row=len(entries), column=0, columnspan=2, sticky="e", pady=(7, 0)
        )
        modal.bind("<Return>", lambda _e: ap_dung())
        modal.bind("<Escape>", lambda _e: modal.destroy())
        modal.grab_set()
        entries[0].focus_set()

    def _cau_hinh_nhieu(self):
        if self.che_do.get() != CHE_DO[1]:
            return None
        ma, _, ten = NHIEU[self.nhieu.get()]
        cao = {"gaussian": 255, "salt_pepper": 100, "speckle": 2}[ma]
        muc = so_thap_phan(self.muc.get(), ten, 0, cao)
        try:
            seed = int(self.seed.get())
            if not 0 <= seed <= 2**32 - 1:
                raise ValueError
        except ValueError:
            raise ValueError("Seed phải là số nguyên từ 0 đến 4294967295.") from None
        return ma, muc / 100 if ma == "salt_pepper" else muc, seed

    def chay(self):
        if self.anh is None or self.dang_chay:
            return
        try:
            nhieu = self._cau_hinh_nhieu()
        except ValueError as err:
            messagebox.showerror("Thông số nhiễu", str(err), parent=self.root)
            return
        self.dang_chay = True
        self.muc_thay_doi = False
        self._nut_sau()
        self.ghi_chu.set("Đang xử lý ảnh bằng bốn bộ lọc…")
        self.tien_do.pack(side="right")
        self.tien_do.start(12)
        bo_loc = BoLoc(int(self.kernel.get().split()[0]), *self.tham_so_them)
        tac_vu = self.worker.submit(xu_ly, self.anh, self.tham_chieu, bo_loc, nhieu)
        self.root.after(30, self._cho_ket_qua, tac_vu)

    def mo_bieu_do(self):
        if self.dang_chay or self.anh is None:
            return
        anh_goc = self.anh if self.che_do.get() == CHE_DO[1] else self.tham_chieu
        if anh_goc is None:
            return
        try:
            seed = int(self.seed.get())
            if not 0 <= seed <= 2**32 - 1:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Thông số nhiễu", "Seed phải là số nguyên từ 0 đến 4294967295.",
                parent=self.root,
            )
            return

        self.dang_chay = True
        self._nut_sau()
        self.ghi_chu.set("Đang tính biểu đồ cho ba mô hình nhiễu và các mức Gaussian…")
        self.tien_do.pack(side="right")
        self.tien_do.start(12)
        bo_loc = BoLoc(int(self.kernel.get().split()[0]), *self.tham_so_them)
        tac_vu = self.worker.submit(tinh_bieu_do, anh_goc, bo_loc, seed)
        self.root.after(30, self._cho_bieu_do, tac_vu, seed)

    def _cho_bieu_do(self, tac_vu, seed):
        if not tac_vu.done():
            self.root.after(45, self._cho_bieu_do, tac_vu, seed)
            return
        self.dang_chay = False
        self.tien_do.stop()
        self.tien_do.pack_forget()
        try:
            ket_qua = tac_vu.result()
        except (ValueError, OSError, MemoryError, cv2.error) as err:
            self.ghi_chu.set("Không thể tạo biểu đồ.")
            messagebox.showerror(
                "So sánh nhiễu", str(err) or "Không đủ bộ nhớ để xử lý ảnh.",
                parent=self.root,
            )
        else:
            self.ghi_chu.set("Đã tính xong biểu đồ so sánh.")
            self._cua_so_bieu_do(ket_qua, seed)
        self._nut_sau()

    def _cua_so_bieu_do(self, ket_qua, seed):
        cua_so = tk.Toplevel(self.root, padx=12, pady=10, bg=TRANG)
        cua_so.title("So sánh PSNR và SSIM")
        cua_so.geometry("1180x650")
        cua_so.minsize(850, 480)
        cua_so.transient(self.root)
        tabs = ttk.Notebook(cua_so)
        tabs.pack(fill="both", expand=True)
        for ten_tab, khoa, ham_ve in (
            ("Sơ đồ cột", "loai_nhieu", ve_bieu_do),
            ("Đồ thị biến thiên", "muc_gaussian", ve_bieu_do_duong),
        ):
            tab = tk.Frame(tabs, bg=TRANG)
            tabs.add(tab, text=ten_tab)
            khung = tk.Frame(tab, bg=TRANG)
            khung.pack(fill="both", expand=True, pady=(8, 0))
            for i in range(2):
                khung.grid_columnconfigure(i, weight=1, uniform="bieu_do")
            khung.grid_rowconfigure(0, weight=1)
            for i, chi_so in enumerate(("psnr", "ssim")):
                canvas = tk.Canvas(
                    khung, bg=TRANG, highlightthickness=0, width=540, height=480
                )
                canvas.grid(row=0, column=i, sticky="nsew", padx=5)
                canvas.bind(
                    "<Configure>",
                    lambda _e, c=canvas, m=chi_so, k=khoa, ve=ham_ve:
                        ve(c, ket_qua[k], m),
                )
        nhan(
            cua_so,
            f"Ba mô hình: Gaussian σ=18 · Muối tiêu 8% · Speckle σ=0,18. "
            f"Biểu đồ Gaussian: σ = 10, 20, 35, 50 · Seed={seed}",
            co=9, mau=PHU,
        ).pack(anchor="w", pady=(8, 0))

    def _cho_ket_qua(self, tac_vu):
        if not tac_vu.done():
            self.root.after(45, self._cho_ket_qua, tac_vu)
            return
        self.dang_chay = False
        self.tien_do.stop()
        self.tien_do.pack_forget()
        try:
            self.ket_qua, self.tham_chieu_ket_qua = tac_vu.result()
        except (ValueError, OSError, MemoryError, cv2.error) as err:
            self.ghi_chu.set("Xử lý ảnh chưa hoàn tất.")
            messagebox.showerror("Xử lý ảnh", str(err) or "Không đủ bộ nhớ để xử lý ảnh.", parent=self.root)
        else:
            self.xem_goc.set(False)
            self._cap_nhat_bang()
            if self.tham_chieu_ket_qua is None:
                self.thong_tin_diem.set("Cần ảnh sạch để tính PSNR, SSIM và MSE.")
            elif min(self.anh.shape[:2]) < 11:
                self.thong_tin_diem.set("Ảnh nhỏ hơn cửa sổ 11 × 11 nên bảng để trống SSIM.")
            else:
                self.thong_tin_diem.set("So với ảnh sạch · PSNR và SSIM cao hơn, MSE thấp hơn là tốt hơn.")
            if self.muc_thay_doi:
                self.ghi_chu.set("Kết quả dùng thiết lập lúc bắt đầu. Chạy lại để cập nhật.")
            else:
                self.ghi_chu.set("Đã xử lý xong. Chọn bộ lọc trong bảng để đổi ảnh xem.")
        self._nut_sau()
        self._hen_ve()

    def _cap_nhat_bang(self):
        for ma, ten in PHUONG_PHAP.items():
            kq = self.ket_qua.get(ma)
            so = (
                dinh_dang(kq.psnr, 2), dinh_dang(kq.ssim, 3),
                dinh_dang(kq.mse, 2), dinh_dang(kq.ms, 2),
            ) if kq else ("—",) * 4
            self.bang.item(ma, values=(ten, *so))
        if self.ket_qua:
            self.bang.selection_set(self.ma)
        else:
            self.bang.selection_remove(*self.bang.selection())

    def _chon_dong(self, _e):
        dong = self.bang.selection()
        if dong and self.ket_qua:
            self.ma = dong[0]
            self._hen_ve()

    def _hen_ve(self):
        if self.hen_ve is not None:
            self.root.after_cancel(self.hen_ve)
        self.hen_ve = self.root.after(22, self._ve)

    def _ve(self):
        self.hen_ve = None
        kq = self.ket_qua.get(self.ma)
        dau_vao = self.ket_qua["noisy"].anh if self.ket_qua else self.anh
        self.ten_truoc.set("Trước lọc")
        if self.xem_goc.get() and self.tham_chieu_ket_qua is not None:
            dau_vao = self.tham_chieu_ket_qua
            self.ten_truoc.set("Ảnh gốc đối chiếu")
        self.ten_sau.set(f"Sau lọc · {PHUONG_PHAP[self.ma]}" if kq and self.ma != "noisy" else
                         ("Ảnh trước lọc" if kq else "Sau lọc"))
        self._ve_anh(self.canvas[0], dau_vao, "Mở ảnh hoặc chọn ảnh mẫu")
        self._ve_anh(self.canvas[1], kq.anh if kq else None, "Kết quả sẽ hiện ở đây")

    def _ve_anh(self, canvas, anh, rong):
        canvas.delete("all")
        w, h = max(1, canvas.winfo_width() - 12), max(1, canvas.winfo_height() - 12)
        canvas.configure(cursor="fleur" if anh is not None and self.zoom.get() == "100%" else "")
        tam = (canvas.winfo_width() // 2, canvas.winfo_height() // 2)
        if anh is None:
            canvas.create_text(*tam, text=rong, fill="#c6dad8", font=("Segoe UI", 10))
            canvas.anh_hien_thi = None
            return
        ah, aw = anh.shape[:2]
        if self.zoom.get() == "100%":
            rw, rh = min(w, aw), min(h, ah)
            x = min(aw - rw, max(0, int(self.tam_nhin[0] * aw) - rw // 2))
            y = min(ah - rh, max(0, int(self.tam_nhin[1] * ah) - rh // 2))
            anh = anh[y:y + rh, x:x + rw]
        else:
            ti_le = min(w / aw, h / ah, 1.0)
            if ti_le < 1:
                anh = cv2.resize(anh, (max(1, round(aw * ti_le)), max(1, round(ah * ti_le))),
                                 interpolation=cv2.INTER_AREA)
        if anh.ndim == 3:
            anh = cv2.cvtColor(anh, cv2.COLOR_BGR2RGB)
        canvas.anh_hien_thi = ImageTk.PhotoImage(Image.fromarray(anh), master=self.root)
        canvas.create_image(*tam, image=canvas.anh_hien_thi, anchor="center")

    def _bat_dau_keo(self, e):
        if self.zoom.get() == "100%":
            self.keo = (e.x, e.y, *self.tam_nhin)

    def _keo(self, e):
        if self.keo is not None and self.anh is not None and self.zoom.get() == "100%":
            x, y, tx, ty = self.keo
            h, w = self.anh.shape[:2]
            self.tam_nhin = (
                min(1, max(0, tx - (e.x - x) / w)),
                min(1, max(0, ty - (e.y - y) / h)),
            )
            self._hen_ve()

    def luu_anh(self):
        if self.dang_chay or not self.ket_qua:
            return
        ten = filedialog.asksaveasfilename(
            title="Lưu ảnh đang chọn", defaultextension=".png", filetypes=[("Ảnh PNG", "*.png")],
            initialfile=f"{self.nguon.stem}_{self.ma}.png", parent=self.root,
        )
        if ten:
            try:
                path = Path(ten)
                if path.suffix.lower() != ".png":
                    raise ValueError("Chọn tên tệp có đuôi .png.")
                ghi_png(path, self.ket_qua[self.ma].anh)
            except (OSError, cv2.error, ValueError) as err:
                messagebox.showerror("Không lưu được ảnh", str(err), parent=self.root)
            else:
                self.ghi_chu.set(f"Đã lưu {path.name}")

    def xuat_csv(self):
        if self.dang_chay or not self.ket_qua:
            return
        ten = filedialog.asksaveasfilename(
            title="Xuất bảng kết quả", defaultextension=".csv", filetypes=[("Bảng CSV", "*.csv")],
            initialfile=f"{self.nguon.stem}_chi_so.csv", parent=self.root,
        )
        if ten:
            try:
                with Path(ten).open("w", encoding="utf-8-sig", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(("Bộ lọc", "PSNR (dB)", "SSIM", "MSE", "Thời gian (ms)"))
                    for ma, kq in self.ket_qua.items():
                        writer.writerow((PHUONG_PHAP[ma], kq.psnr, kq.ssim, kq.mse, kq.ms))
            except OSError as err:
                messagebox.showerror("Không xuất được CSV", str(err), parent=self.root)
            else:
                self.ghi_chu.set(f"Đã lưu {Path(ten).name}")

    def dong(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    cv2.setNumThreads(1)
    root = tk.Tk()
    UngDung(root)
    root.mainloop()


if __name__ == "__main__":
    main()
