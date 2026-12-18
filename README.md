# Chapter 6 – xLSTM Car Price Forecast

## ผู้จัดทำ

- **ชื่อ-นามสกุล:** โอซามุ เอกุจิ         
- **รหัสนักศึกษา:** 6814951032

## โมเดล AI ที่ใช้

**xLSTM (Extended Long Short-Term Memory)**, ใช้ block แบบ **mLSTM** (matrix memory)

- Source code / library: https://github.com/NX-AI/xlstm (`pip install xlstm`)
- Paper: Beck et al., *xLSTM: Extended Long Short-Term Memory*, NeurIPS 2024, https://arxiv.org/abs/2405.04517

xLSTM เป็น Recurrent Neural Network รุ่นใหม่จากทีมผู้คิดค้น LSTM เดิม (Sepp Hochreiter) โดยเพิ่ม 2 อย่าง:
1. **Exponential gating** ช่วยให้โมเดล "แก้ไข" สิ่งที่จำไว้ก่อนหน้าได้ดีขึ้น
2. **Matrix memory (mLSTM)** เก็บ memory เป็นเมทริกซ์แทนเวกเตอร์ จึงจุข้อมูลได้มากขึ้นและคำนวณแบบขนานได้

## รายละเอียดการทำงานของแอปพลิเคชัน

แอปนี้ทำนายราคารถ "คันถัดไป" จากลำดับราคารถในไฟล์ `cars.json` แล้วแสดงผลบนหน้าเว็บ (Dashboard)

```
cars.json ──► xlstm_car_forecast.py ──► xlstm_results.json ──► index.html (เบราว์เซอร์)
              (เทรน + ทำนายด้วย xLSTM)     (ผลลัพธ์)              (fetch มาแสดงเป็นกราฟ/การ์ด)
```

**ขั้นตอนการทำงาน**

1. **โหลดข้อมูล:** อ่านชื่อและราคารถจาก `cars.json` แล้วแปลงข้อความราคา เช่น `"25,000 USD"` เป็นตัวเลข
2. **เตรียมข้อมูล:** Normalize ราคาให้อยู่ในช่วง 0–1 (min-max) แล้วตัดเป็น sliding window
   (ราคา 2 คันก่อนหน้า → ราคาคันถัดไป)
3. **เทรนโมเดล:** `Linear(1→16) → xLSTM Block Stack (mLSTM) → Linear(16→1)`
   ใช้ Adam optimizer + Cosine LR schedule, MSE loss, 1,000 epochs
4. **ทำนาย:** ใช้ราคารถ 2 คันล่าสุดทำนายราคาคันถัดไป และคำนวณค่าคลาดเคลื่อน (MAPE) ของแต่ละคัน
5. **บันทึกผล:** เขียนผลทั้งหมด (ค่าทำนาย, loss history, config) ลง `xlstm_results.json`
6. **แสดงผลฝั่ง Client:** `index.html` ใช้ `fetch()` โหลด `cars.json` และ `xlstm_results.json` แล้วแสดง
   - การ์ดสรุป: ราคาที่ทำนาย, MAPE, final loss, จำนวนพารามิเตอร์
   - กราฟเปรียบเทียบราคาจริงกับราคาที่ทำนาย (hover เพื่อดูค่า, กดดูเป็นตารางได้)
   - กราฟ Training loss ราย epoch
   - การ์ดรถแต่ละคันพร้อมค่าที่โมเดลทำนาย

> หมายเหตุ: ข้อมูลมีแค่ 5 คัน (ได้ training samples 3 ชุด) งานนี้จึงมีไว้สาธิตการนำ xLSTM มาใช้งานร่วมกับเว็บฝั่งลูกข่าย ไม่ได้ทำนายราคารถจริงได้แม่นยำ

## ผลลัพธ์

| รถ | ราคาจริง (USD) | xLSTM ทำนาย (USD) | คลาดเคลื่อน |
|---|---:|---:|---:|
| Toyota Camry | 25,000 | – | – |
| Honda Accord | 24,000 | – | – |
| Ford F-150 | 30,000 | 27,568 | -8.11% |
| BMW 3 Series | 40,000 | 42,284 | +5.71% |
| Porsche 911 GT3 RS | 758,552 | 758,425 | -0.02% |
| **รถคันถัดไป (Forecast)** | – | **840,018** | – |

MAPE (training) = 4.61%, final loss = 6.9e-6, พารามิเตอร์ 5,013 ตัว
(ค่าอาจต่างไปเล็กน้อยตามเครื่องและเวอร์ชันของ PyTorch)

## วิธีติดตั้งและรันโปรแกรม (Setup Instructions)

ต้องใช้ **Python 3.10 ขึ้นไป** (ทดสอบกับ Python 3.13, ใช้ CPU ได้ ไม่ต้องมี GPU)

### 1. สร้างและเปิดใช้งาน virtual environment

**Windows (PowerShell)**
```powershell
cd Chapter6
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
cd Chapter6
python3 -m venv .venv
source .venv/bin/activate
```

### 2. ติดตั้ง dependencies

```bash
pip install -r requirements.txt
```

### 3. เทรนโมเดลและสร้างผลลัพธ์

```bash
python xlstm_car_forecast.py
```

สคริปต์จะแสดง loss ระหว่างเทรนและสรุปผลการทำนาย แล้วบันทึกลง `xlstm_results.json`

### 4. เปิดหน้าเว็บ

ต้องเปิดผ่าน web server เพราะเบราว์เซอร์ไม่ยอมให้ `fetch()` ไฟล์ตอนเปิดแบบ `file://`

```bash
python -m http.server 8000
```

จากนั้นเปิดเบราว์เซอร์ไปที่ **http://localhost:8000/index.html**

## รูปภาพผลการทำงาน (Screenshots / Demo)

### 1. ผลการเทรนโมเดลใน Terminal

ผลจากคำสั่ง `python xlstm_car_forecast.py`:

```
xLSTM model  |  parameters: 5,013  |  training samples: 3
  ...
  epoch  600/1000  loss = 0.000101
  epoch  800/1000  loss = 0.000010
  epoch 1000/1000  loss = 0.000007

=== ผลลัพธ์ ===
  Toyota Camry           actual       25,000   predicted            -
  Honda Accord           actual       24,000   predicted            -
  Ford F-150             actual       30,000   predicted       27,568
  BMW 3 Series           actual       40,000   predicted       42,284
  Porsche 911 GT3 RS     actual      758,552   predicted      758,425

  Next car price forecast : $840,017.97
  MAPE (training)         : 4.61%
  Saved -> xlstm_results.json
```

### 2. ส่วนสรุปผลและกราฟ

การ์ดแสดงราคาที่ทำนาย, MAPE, loss และจำนวนพารามิเตอร์ ด้านล่างมีกราฟเปรียบเทียบราคาจริง (จุดทึบสีฟ้า) กับค่าที่ xLSTM ทำนาย (วงแหวนสีส้ม) และกราฟ Training loss ที่ลดลงตลอดการเทรน

<img width="1917" height="1093" alt="Screenshot 2026-12-18 101435" src="https://github.com/user-attachments/assets/b5b3bae9-a423-42f0-8ea8-62482c263a12" />


### 3. หน้า Dashboard ทั้งหน้า

การ์ดรถแต่ละคันแสดงราคาจริง ราคาที่โมเดลทำนาย และ % คลาดเคลื่อน ส่วนการ์ดเส้นประสีส้มคือผลพยากรณ์ราคารถคันถัดไป

<img width="1917" height="1088" alt="Screenshot 2026-12-18 101450" src="https://github.com/user-attachments/assets/8a5e65b3-a37b-41f2-82d0-4c73167d0db5" />


## โครงสร้างไฟล์

```
Chapter6/
├── index.html              # หน้าเว็บ Dashboard (ฝั่ง Client)
├── xlstm_car_forecast.py   # สคริปต์เทรนและทำนายด้วย xLSTM
├── cars.json               # ข้อมูลรถ (ชื่อ, ราคา, รูป, คำอธิบาย)
├── xlstm_results.json      # ผลลัพธ์ที่สคริปต์สร้างขึ้น
├── requirements.txt        # dependencies ของงานนี้
├── screenshots/            # รูปผลการทำงาน
└── README.md
```
#   C h a p t e r 6 
 
 #   C h a p t e r 6 
 
 
