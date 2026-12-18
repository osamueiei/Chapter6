"""
xLSTM Car Price Forecast
------------------------
อ่านราคารถจาก cars.json -> เทรนโมเดล xLSTM (mLSTM block) แบบ sliding window
-> ทำนายราคาคันถัดไป -> บันทึกผลลง xlstm_results.json ให้หน้าเว็บ (index.html) แสดงผล

รัน:  python xlstm_car_forecast.py
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from xlstm import (
    mLSTMBlockConfig,
    mLSTMLayerConfig,
    xLSTMBlockStack,
    xLSTMBlockStackConfig,
)

# ----------------------------------------------------------------------------
# การตั้งค่า (Hyperparameters)
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "cars.json"
RESULT_FILE = BASE_DIR / "xlstm_results.json"

CONFIG = {
    "window_size": 2,        # ใช้ราคารถ 2 คันก่อนหน้า ทำนายคันถัดไป
    "embedding_dim": 16,
    "num_heads": 2,
    "num_blocks": 1,
    "conv1d_kernel_size": 2,
    "epochs": 1000,
    "learning_rate": 0.01,
    "seed": 42,
    "log_every": 10,         # เก็บค่า loss ทุก ๆ กี่ epoch (ไว้วาดกราฟ)
}


# ----------------------------------------------------------------------------
# ข้อมูล
# ----------------------------------------------------------------------------
def parse_price(value: str) -> float:
    """แปลง '25,000 USD' -> 25000.0"""
    return float(re.sub(r"[^\d.]", "", value))


def load_cars() -> tuple[list[str], np.ndarray]:
    with DATA_FILE.open("r", encoding="utf-8") as file:
        cars = json.load(file)
    names = [car["name"] for car in cars]
    prices = np.asarray([parse_price(car["price"]) for car in cars], dtype=np.float32)
    return names, prices


class PriceScaler:
    """Min-max scaling: แปลงราคาให้อยู่ในช่วง 0-1 ก่อนส่งเข้าโมเดล และแปลงกลับเป็น USD ตอนทำนาย"""

    def fit(self, prices: np.ndarray) -> "PriceScaler":
        self.minimum = float(prices.min())
        self.scale = float(prices.max() - prices.min())
        if self.scale == 0:
            raise ValueError("ราคารถต้องมีอย่างน้อย 2 ค่าที่ต่างกัน")
        return self

    def transform(self, prices: np.ndarray) -> np.ndarray:
        return (prices - self.minimum) / self.scale

    def inverse(self, values: np.ndarray | float) -> np.ndarray | float:
        return np.maximum(np.asarray(values) * self.scale + self.minimum, 0.0)


def make_windows(series: np.ndarray, window: int) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = [series[i:i + window] for i in range(len(series) - window)]
    targets = [series[i + window] for i in range(len(series) - window)]
    x = torch.as_tensor(np.asarray(inputs), dtype=torch.float32).unsqueeze(-1)  # (N, W, 1)
    y = torch.as_tensor(np.asarray(targets), dtype=torch.float32)               # (N,)
    return x, y


# ----------------------------------------------------------------------------
# โมเดล
# ----------------------------------------------------------------------------
class CarPriceXLSTM(nn.Module):
    """Linear(1 -> d) -> xLSTM block stack (mLSTM) -> Linear(d -> 1)"""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = cfg["embedding_dim"]
        w = cfg["window_size"]
        self.input_projection = nn.Linear(1, d)
        self.xlstm = xLSTMBlockStack(
            xLSTMBlockStackConfig(
                mlstm_block=mLSTMBlockConfig(
                    mlstm=mLSTMLayerConfig(
                        embedding_dim=d,
                        num_heads=cfg["num_heads"],
                        conv1d_kernel_size=cfg["conv1d_kernel_size"],
                        context_length=w,
                    )
                ),
                context_length=w,
                num_blocks=cfg["num_blocks"],
                embedding_dim=d,
            )
        )
        self.output_projection = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.xlstm(self.input_projection(x))
        return self.output_projection(h[:, -1, :]).squeeze(-1)


# ----------------------------------------------------------------------------
# เทรน + ทำนาย
# ----------------------------------------------------------------------------
def train(model: nn.Module, x: torch.Tensor, y: torch.Tensor, cfg: dict) -> list[dict]:
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    # ค่อย ๆ ลด learning rate (cosine) ให้ loss นิ่งช่วงท้ายการเทรน
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    loss_fn = nn.MSELoss()
    history: list[dict] = []

    model.train()
    for epoch in range(1, cfg["epochs"] + 1):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch == 1 or epoch % cfg["log_every"] == 0:
            history.append({"epoch": epoch, "loss": round(loss.item(), 8)})
        if epoch % 200 == 0:
            print(f"  epoch {epoch:>4}/{cfg['epochs']}  loss = {loss.item():.6f}")
    return history


def main() -> None:
    torch.manual_seed(CONFIG["seed"])
    names, prices = load_cars()
    window = CONFIG["window_size"]
    if len(prices) <= window:
        raise ValueError(f"cars.json ต้องมีรถอย่างน้อย {window + 1} คัน")

    scaler = PriceScaler().fit(prices)
    normalized = scaler.transform(prices)
    x_train, y_train = make_windows(normalized, window)

    model = CarPriceXLSTM(CONFIG)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"xLSTM model  |  parameters: {n_params:,}  |  training samples: {len(x_train)}")

    start = time.perf_counter()
    history = train(model, x_train, y_train, CONFIG)
    train_seconds = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        fitted = scaler.inverse(model(x_train).numpy())
        latest = torch.as_tensor(normalized[-window:], dtype=torch.float32).view(1, window, 1)
        next_price = float(scaler.inverse(model(latest).item()))

    # ผลการทำนายย้อนหลังของรถแต่ละคัน (คันแรก ๆ ที่ยังไม่ครบ window จะไม่มีค่าทำนาย)
    points = []
    for i, (name, price) in enumerate(zip(names, prices.tolist())):
        pred = float(fitted[i - window]) if i >= window else None
        points.append({
            "name": name,
            "actual_usd": float(price),
            "predicted_usd": round(pred, 2) if pred is not None else None,
            "error_pct": round((pred - price) / price * 100, 2) if pred is not None else None,
        })

    errors = [abs(p["error_pct"]) for p in points if p["error_pct"] is not None]
    result = {
        "model": "xLSTM (mLSTM block)",
        "model_source": "https://github.com/NX-AI/xlstm",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": CONFIG,
        "parameters": n_params,
        "training_samples": len(x_train),
        "training_seconds": round(train_seconds, 2),
        "final_training_loss": history[-1]["loss"],
        "mape_pct": round(float(np.mean(errors)), 2),
        "predicted_next_price_usd": round(next_price, 2),
        "points": points,
        "loss_history": history,
    }

    RESULT_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ผลลัพธ์ ===")
    for p in points:
        pred = f"{p['predicted_usd']:>12,.0f}" if p["predicted_usd"] is not None else f"{'-':>12}"
        print(f"  {p['name']:<22} actual {p['actual_usd']:>12,.0f}   predicted {pred}")
    print(f"\n  Next car price forecast : ${next_price:,.2f}")
    print(f"  MAPE (training)         : {result['mape_pct']}%")
    print(f"  Saved -> {RESULT_FILE.name}")


if __name__ == "__main__":
    main()
