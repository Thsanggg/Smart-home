import sys, datetime as dt
from functools import lru_cache
import numpy as np, requests
from sklearn.ensemble import RandomForestRegressor
from PyQt5.QtCore import QThread, QTimer, pyqtSignal as Signal, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QApplication, QMainWindow, QVBoxLayout
import pyqtgraph as pg           
from ui_main import Ui_MainWindow
try:
    import icons_rc               
except ImportError:
    pass                          

LAT, LON = 10.82, 106.63          # TP.HCM
W = "https://api.open-meteo.com/v1/forecast"
OLD = "https://archive-api.open-meteo.com/v1/archive"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"

def lay_du_lieu(url, var, start, end):
    """Trả về mảng (số ngày, 24 giờ)."""
    r = requests.get(url, timeout=30, params=dict(latitude=LAT, longitude=LON, hourly=var,
        start_date=start.isoformat(), end_date=end.isoformat(), timezone="Asia/Ho_Chi_Minh"))
    r.raise_for_status()
    return np.array(r.json()["hourly"][var], dtype=float).reshape(-1, 24)

@lru_cache
def lay_du_lieu_cu(url, var, start, end):
    return lay_du_lieu(url, var, start, end)     # dữ liệu năm cũ

def tao_mau(series):
    """Mỗi mẫu: biết số liệu đến giờ t, đoán mức THAY ĐỔI sau h = 1..3 giờ."""
    X, y, when = [], [], []
    for t in range(23, len(series)-1):
        for h in range(1, 4):
            if t+h >= len(series): break
            row = dac_trung(series, t, h); target = series[t+h] - series[t]
            if not np.isnan(row).any() and not np.isnan(target):
                X.append(row); y.append(target); when.append(t+h)
    return np.array(X), np.array(y), np.array(when)

def dac_trung(s, t, h):
    angle = (t+h) % 24 * 2*np.pi/24
    return [np.sin(angle), np.cos(angle), h, s[t],
            s[t]-s[t-1], s[t]-s[t-3],          # xu hướng vài giờ gần nhất
            s[t+h-24]-s[t]]                    # cùng giờ đó hôm qua

def huan_luyen(X, y):
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(X, y)

def du_doan(recent_url, old_url, var):
    today, day = dt.date.today(), dt.timedelta(days=1)
    now = dt.datetime.now().hour
    recent = lay_du_lieu(recent_url, var, today - 30*day, today).ravel()
    recent = recent[:len(recent) - 23 + now]   # bỏ các giờ chưa tới
    X, y, when = tao_mau(recent)
    old = []
    for years in (1, 2):                       # cùng thời điểm 2 năm trước, ±15 ngày
        d = today - dt.timedelta(days=365*years)
        old.append(tao_mau(lay_du_lieu_cu(old_url, var, d - 15*day, d + 15*day).ravel())[:2])
    ox = np.vstack([o[0] for o in old]); oy = np.hstack([o[1] for o in old])

    # đo sai số: giấu 48 giờ cuối, cho máy đoán rồi so với số thực
    cut = len(recent) - 48
    past, test = when < cut, when >= cut
    model = huan_luyen(np.vstack([X[past], ox]), np.hstack([y[past], oy]))
    mae = np.mean(np.abs(model.predict(X[test]) - y[test]))
    naive = np.mean(np.abs(y[test]))           # so với cách "giữ nguyên giá trị"

    model = huan_luyen(np.vstack([X, ox]), np.hstack([y, oy]))
    t = len(recent) - 1
    change = model.predict([dac_trung(recent, t, h) for h in (1, 2, 3)])
    actual = recent[-(now+1):]
    return actual, np.r_[actual[-1], actual[-1] + change], mae, naive

class TaiDuLieu(QThread):
    done = Signal(dict); fail = Signal(str)
    def run(self):
        try:
            self.done.emit({"pm": du_doan(AIR, AIR, "pm2_5"),
                            "temp": du_doan(W, OLD, "temperature_2m"),
                            "hum": du_doan(W, OLD, "relative_humidity_2m")})
        except Exception as e:
            self.fail.emit(str(e))

STYLE = """
QMainWindow,#central{background:#eef4f8} QLabel{color:#14324a;font-size:14px}
QFrame#cardLeft,QFrame#cardPur,QFrame#cardAc,QFrame#cardVac{background:white;border-radius:14px}
QPushButton{padding:8px;border-radius:8px;background:#e3edf5;color:#14324a}
QPushButton:checked{background:#0a84c6;color:white}
QLabel#lblTitle{font-size:24px;font-weight:bold}
"""

class Main(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__(); self.setupUi(self); self.setStyleSheet(STYLE)
        self.values = {}
        self.cmbVac.addItems(["Tiêu chuẩn", "Mạnh", "Yên lặng"])
        self.plots = {}
        for key, holder, title, unit, color in [
            ("pm", self.chartPm, "Bụi mịn PM2.5", "µg/m³", "#0f9488"),
            ("temp", self.chartTemp, "Nhiệt độ", "°C", "#e8590c"),
            ("hum", self.chartHum, "Độ ẩm", "%", "#1c7ed6")]:
            p = pg.PlotWidget(background="w", title=title)
            p.setLabel("left", unit); p.setLabel("bottom", "Giờ")
            p.showGrid(x=True, y=True, alpha=0.3); p.setXRange(0, 26)
            p.getAxis("bottom").setTicks([[(h, f"{h % 24:02d}h") for h in range(0, 27, 3)]])
            QVBoxLayout(holder).addWidget(p); self.plots[key] = (p, color)
        self.btnAuto.toggled.connect(self.doi_che_do)
        self.sldPur.valueChanged.connect(self.cap_nhat_thiet_bi)
        self.spnAc.valueChanged.connect(self.cap_nhat_thiet_bi)
        self.cmbVac.currentTextChanged.connect(self.cap_nhat_thiet_bi)
        self.btnAc.toggled.connect(self.cap_nhat_thiet_bi); self.btnVac.toggled.connect(self.cap_nhat_thiet_bi)
        self.loader = TaiDuLieu(); self.loader.done.connect(self.ve_do_thi)
        self.loader.fail.connect(lambda m: self.statusBar().showMessage("Lỗi tải dữ liệu: " + m))
        self.clock = QTimer(self, interval=1000, timeout=self.cap_nhat_gio); self.clock.start()
        self.api = QTimer(self, interval=5*60*1000, timeout=self.loader.start); self.api.start()
        self.loader.start(); self.cap_nhat_gio()

    def hien_anh(self, label, name, fallback):
        pix = QPixmap(f":/icons/{name}.png")
        if pix.isNull(): label.setText(fallback)
        else: label.setPixmap(pix.scaled(80, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def cap_nhat_gio(self):
        now = dt.datetime.now()
        name, text, emoji = (("sang", "Buổi sáng", "🌅") if 5 <= now.hour < 12 else
                             ("chieu", "Buổi chiều", "☀️") if 12 <= now.hour < 18 else
                             ("toi", "Buổi tối", "🌙"))
        self.hien_anh(self.imgPeriod, name, emoji); self.txtPeriod.setText(text)
        self.canh_bao()
        self.lblClock.setText(now.strftime("%H:%M:%S  %d/%m/%Y"))
        if self.btnAuto.isChecked(): self.chay_tu_dong()
        self.cap_nhat_thiet_bi()

    def canh_bao(self):
        if not self.values:
            text, color = "Đang chờ dữ liệu...", "#6c757d"
        else:
            v, warns = self.values, []
            if v.get("pm", 0) > 35: warns.append("Đang nhiều bụi")
            if v.get("hum", 0) > 85: warns.append("Trời đang rất ẩm")
            if v.get("temp", 0) >= 34: warns.append("Trời đang rất nóng")
            text = "⚠ CẢNH BÁO\n" + "\n".join(warns) if warns else "✔ Bình thường"
            color = "#d9480f" if warns else "#2b8a3e"
        self.lblWarn.setText(text)
        self.lblWarn.setStyleSheet(f"background:{color}; color:white; border-radius:8px; padding:10px; font-weight:bold")

    def doi_che_do(self, on):
        self.btnAuto.setText("Chế độ: Tự động" if on else "Chế độ: Chỉnh tay")
        for widget in (self.sldPur, self.spnAc, self.btnAc, self.cmbVac, self.btnVac):
            widget.setEnabled(not on)
        self.cap_nhat_gio()

    def chay_tu_dong(self):
        pm, temp = self.values.get("pm", 0), self.values.get("temp", 0)
        self.sldPur.setValue(3 if pm > 55 else 2 if pm > 35 else 1 if pm > 15 else 0)
        self.btnAc.setChecked(temp >= 29)
        self.spnAc.setValue(26)
        self.btnVac.setChecked(dt.datetime.now().hour == 9)   # hút bụi 9h-10h

    def cap_nhat_thiet_bi(self, *_):
        level, ac, vac = self.sldPur.value(), self.btnAc.isChecked(), self.btnVac.isChecked()
        for label, key, on, icon in [(self.imgPur, "pur", level > 0, "🌀"),
                                     (self.imgAc, "ac", ac, "❄️"), (self.imgVac, "vac", vac, "🧹")]:
            self.hien_anh(label, f"{key}_{'on' if on else 'off'}", icon if on else "⭕")
        self.txtPur.setText(f"Máy lọc: mức {level}" if level else "Máy lọc: Tắt")
        self.txtAc.setText(f"Điều hòa: {self.spnAc.value()} °C" if ac else "Điều hòa: Tắt")
        self.txtVac.setText(f"Máy hút bụi: {self.cmbVac.currentText()}" if vac else "Máy hút bụi: Tắt")

    def ve_do_thi(self, data):
        for key, (actual, future, *_) in data.items():
            plot, color = self.plots[key]; plot.clear()
            n = len(actual) - 1
            plot.plot(np.arange(n+1), actual, pen=pg.mkPen(color, width=3), connect="finite")
            plot.plot(np.arange(n, n+4), future, pen=pg.mkPen(color, width=3, style=Qt.DashLine))
            plot.addItem(pg.InfiniteLine(n, pen=pg.mkPen("#888", style=Qt.DashLine),
                         label="bây giờ → dự đoán", labelOpts={"position": 0.9, "color": "#555"}))
            self.values[key] = float(actual[-1])
        self.statusBar().showMessage("Sai số MAE 48h gần nhất (mô hình / giữ nguyên):  " + "   ".join(
            f"{k}: {v[2]:.2f} / {v[3]:.2f}" for k, v in data.items()))

app = QApplication(sys.argv)
win = Main(); win.resize(1200, 700); win.show()
sys.exit(app.exec_())
