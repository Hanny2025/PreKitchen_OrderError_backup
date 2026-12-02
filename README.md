# Pre-Kitchen Order Error Detection System

> **ระบบคัดกรองและประเมินความเสี่ยงข้อผิดพลาดของออเดอร์ก่อนเข้าครัว**  
> ประเมินข้อมูล **5,370 ออเดอร์** (**12,234 รายการย่อย**, **32 รายการเมนู**, **4 หมวดหมู่**) ด้วยคะแนนความเสี่ยงแบบผสมผสาน `max(rule_score, p_HGB)` ร่วมกับ `HistGradientBoostingClassifier` และปรับเกณฑ์แจ้งเตือน (`threshold = 0.805`) เพื่อคุมอัตราการแจ้งเตือนความเสี่ยงสูงให้อยู่ที่ **2.42%** (ภายใต้เพดาน `<= 8%`)

---

## สารบัญ (Table of Contents)

- [ภาพรวมและจุดเด่นของโปรเจกต์](#ภาพรวมและจุดเด่นของโปรเจกต์)
- [โครงสร้างไฟล์ในโปรเจกต์](#โครงสร้างไฟล์ในโปรเจกต์)
- [สถาปัตยกรรมและขั้นตอนการทำงาน (Data & Scoring Pipeline)](#สถาปัตยกรรมและขั้นตอนการทำงาน-data--scoring-pipeline)
- [หน้าเว็บเดโมแดชบอร์ดภาษาไทย (`index.html`)](#หน้าเว็บเดโมแดชบอร์ดภาษาไทย-indexhtml)
- [ผลการประเมินประสิทธิภาพโมเดล](#ผลการประเมินประสิทธิภาพโมเดล)
- [การติดตั้งและวิธีรันโปรเจกต์](#การติดตั้งและวิธีรันโปรเจกต์)
- [ทีมผู้จัดทำและการมีส่วนร่วม](#ทีมผู้จัดทำและการมีส่วนร่วม)

---

## ภาพรวมและจุดเด่นของโปรเจกต์

1. **Hybrid Risk Scoring (`max(rule_score, p_HGB)`):**
   - ผสานกฎเกณฑ์เชิงธุรกิจ (`rule_score`) เช่น รายการเมนูว่าง (`n_null_item > 0`), ขนาดตะกร้าใหญ่ (`n_items >= 10`), ช่วงเวลานอกพีค/ดึก (`hour < 11` หรือ `hour >= 22`) เข้ากับความน่าจะเป็นจากโมเดล `HistGradientBoostingClassifier` (`p_HGB`) เพื่อคัดกรองออเดอร์ที่มีแนวโน้มผิดพลาดก่อนส่งเข้าครัว
2. **Workload-Aware Threshold Tuning (`<= 8%` Alert Cap):**
   - ค้นหาค่าเกณฑ์แจ้งเตือน (`threshold = 0.805`) บนชุดเทรนโดยกำหนดข้อจำกัดให้สัดส่วนออเดอร์ที่ถูกแจ้งเตือนไม่เกิน `8%` เพื่อไม่ให้เพิ่มภาระตรวจสอบหน้างานมากเกินไป โดยอัตราการแจ้งเตือนจริงบนชุดทดสอบอยู่ที่ **2.42%**
3. **Actionable Diagnostics & Reporting Outputs:**
   - สร้างคอลัมน์ระบุเหตุผลการพัก/ตรวจทานออเดอร์ (`hold_reason`), ระดับความเสี่ยง (`risk_level`), ตารางสรุปตามชั่วโมง (`hourly_alert_summary.csv`) และตามหมวดหมู่หลัก (`category_alert_summary.csv`) พร้อมกราฟวิเคราะห์ผล (`fig1`–`fig7`) และหน้าเว็บเดโมแดชบอร์ดแบบอินเทอร์แอกทีฟภาษาไทย (`index.html`)

---

## โครงสร้างไฟล์ในโปรเจกต์

```text
PreKitchen_OrderError/
├── data/
│   ├── order_details.csv                  # ข้อมูลรายการสั่งซื้อระดับ line item (12,234 แถว, 5,370 ออเดอร์)
│   └── menu_items.csv                     # ข้อมูลรายการเมนูและหมวดหมู่ (32 รายการ, 4 หมวดหมู่)
├── outputs/
│   ├── test_orders_scored.csv             # [Generated] ผลคะแนนและสถานะการแจ้งเตือนรายออเดอร์บนชุดทดสอบ
│   ├── hourly_alert_summary.csv           # [Generated] สรุปอัตราการแจ้งเตือนรายชั่วโมงเทียบเพดาน <= 8%
│   ├── category_alert_summary.csv         # [Generated] สรุปอัตราการแจ้งเตือนตามหมวดหมู่หลัก
│   └── figures/
│       ├── fig1_revenue_by_category.png   # [Generated] ยอดขายรวมแยกตามหมวดหมู่เมนู
│       ├── fig2_orders_by_hour.png          # [Generated] จำนวนออเดอร์แยกตามชั่วโมง
│       ├── fig3_feature_correlation.png   # [Generated] เมทริกซ์สหสัมพันธ์ของฟีเจอร์ระดับออเดอร์
│       ├── fig4_top10_menu_items.png      # [Generated] อันดับ 10 เมนูที่ถูกสั่งมากที่สุด
│       ├── fig5_risk_score_dist.png       # [Generated] การกระจายตัวของคะแนนความเสี่ยงแบบผสมผสานบนชุดทดสอบ
│       ├── fig6_model_comparison.png      # [Generated] เปรียบเทียบค่า F1 ระหว่างชุดทดสอบและ 5-fold CV
│       └── fig7_confusion_matrix.png      # [Generated] Confusion Matrix ของโมเดล Hybrid บนชุดทดสอบ
├── index.html                             # หน้าเว็บเดโมแดชบอร์ดแบบอินเทอร์แอกทีฟภาษาไทย
├── score.py                               # สคริปต์หลักสำหรับเตรียมฟีเจอร์ เทรน ประเมินผล และส่งออกไฟล์
├── .gitignore                             # รายการไฟล์/โฟลเดอร์ที่ละเว้นใน Git
└── README.md                              # เอกสารอธิบายโปรเจกต์
```

---

## สถาปัตยกรรมและขั้นตอนการทำงาน (Data & Scoring Pipeline)

การทำงานถูกรวบรวมไว้ใน `score.py` และแบ่งเป็นฟังก์ชันตามลำดับขั้นตอน:

- **Step 1 — Data Loading & Feature Engineering (`load_and_prepare_data`):** โหลด `order_details.csv` และ `menu_items.csv` แปลงเวลาเป็น `hour`, `dayofweek`, `is_weekend` ผสานข้อมูลเมนู คำนวณความนิยมของเมนู และสรุปเป็นฟีเจอร์ระดับออเดอร์ 15 ตัวแปร (`n_items`, `n_null_item`, `n_distinct_items`, `has_duplicate_item`, `total_price`, `mean_price`, `max_price`, `min_price`, `n_categories`, `avg_item_pop`, `min_item_pop`, `hour`, `dayofweek`, `is_weekend`, `price_per_item`)
- **Step 2 — Rule Score & Target Generation (`attach_rule_and_target`):** คำนวณ `rule_score` ตามเงื่อนไขขนาดบิล ค่าว่างของ `item_id` และช่วงเวลา พร้อมสร้างตัวแปรเป้าหมาย `error_label` สำหรับการทดลองและประเมินผล
- **Step 3 — Hybrid Training & Threshold Tuning (`tune_threshold`, `train_hybrid_model`):** แบ่งข้อมูล Train/Test (`80:20`, stratified) เทรน `HistGradientBoostingClassifier` คำนวณคะแนนรวม `max(rule_score, p_HGB)` และคัดเลือก `threshold = 0.805` ภายใต้ข้อจำกัดอัตราการแจ้งเตือน `<= 8%`
- **Step 4 — Model Comparison & Export (`compare_candidate_models`, `export_outputs`, `generate_figures`):** เปรียบเทียบโมเดลหลายกลุ่มด้วย 5-fold CV และ Test F1 สร้างตารางสรุป CSV และบันทึกรูปภาพ `fig1`–`fig7` ลงใน `outputs/figures/`

---

## หน้าเว็บเดโมแดชบอร์ดภาษาไทย (`index.html`)

ไฟล์ `index.html` เป็นหน้าเว็บตัวอย่างแบบอินเทอร์แอกทีฟภาษาไทยสำหรับใช้นำเสนอและสำรวจผลลัพธ์ของระบบโดยไม่ต้องพึ่งพาเซิร์ฟเวอร์หลังบ้าน:

- **การ์ดตัวชี้วัดหลัก (KPI Cards):** แสดงค่า `threshold = 0.805`, อัตราการแจ้งเตือนบนชุดทดสอบ `2.42%` (เทียบเพดาน `<= 8%`), F1 Score `0.5843`, Precision `1.0000`, Recall `0.4127` และ ROC AUC `0.7588`
- **ระบบกรองและตารางคิวออเดอร์แจ้งเตือน:** กรองข้อมูลตามระดับความเสี่ยง ช่วงเวลา หมวดหมู่หลัก และคำค้นหา พร้อมแสดง `rule_score`, `p_HGB`, คะแนนผสมผสาน `max(rule_score, p_HGB)` และเหตุผล `hold_reason`
- **แผงเจาะลึกรายออเดอร์ (Single-Order Inspector):** คลิกเลือกแถวในตารางเพื่อดูรายละเอียดตัวแปรของออเดอร์ เทียบคะแนนกับเกณฑ์ `0.805` และอ่านคำอธิบาย `hold_reason`
- **กราฟวิเคราะห์เชิงโต้ตอบ:** แสดงอัตราการแจ้งเตือนรายชั่วโมงและรายหมวดหมู่เทียบเพดาน `<= 8%` รวมถึงเปรียบเทียบค่า F1 ของโมเดลต่างๆ ระหว่างชุดทดสอบและ 5-fold CV

---

## ผลการประเมินประสิทธิภาพโมเดล

ผลการประเมินบนชุดทดสอบ (**1,074 ออเดอร์**) ที่ระดับ Threshold `0.805` (ภายใต้เพดานแจ้งเตือน `<= 8%`):

| ตัววัดผล (Test Set — 1,074 Orders) | ค่าที่ได้ | หมายเหตุ |
| :--- | :---: | :--- |
| Threshold | `0.805` | ปรับภายใต้เงื่อนไข Alert Rate `<= 8%` |
| Alert Rate | `2.42%` | อยู่ในเกณฑ์เพดานที่กำหนด (`<= 8%`) |
| F1 Score | `0.5843` | โมเดล Hybrid `max(rule_score, p_HGB)` |
| Precision | `1.0000` | ความแม่นยำของออเดอร์ที่ถูกแจ้งเตือน |
| Recall | `0.4127` | สัดส่วนออเดอร์ความเสี่ยงสูงที่ตรวจพบ |
| ROC AUC | `0.7588` | ความสามารถในการจำแนกอันดับความเสี่ยง |

---

## การติดตั้งและวิธีรันโปรเจกต์

1. ติดตั้งไลบรารีที่จำเป็น:

   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

2. ตรวจสอบว่าไฟล์ `order_details.csv` และ `menu_items.csv` อยู่ในโฟลเดอร์ `data/` (หรือตำแหน่งที่สคริปต์ค้นหาได้) จากนั้นรันคำสั่ง:

   ```bash
   python score.py
   ```

3. ตรวจสอบไฟล์ผลลัพธ์ในโฟลเดอร์ `outputs/` และกราฟในโฟลเดอร์ `outputs/figures/` หรือเปิดไฟล์ `index.html` ในเบราว์เซอร์เพื่อดูหน้าเว็บเดโมแดชบอร์ดภาษาไทย

---

## ทีมผู้จัดทำและการมีส่วนร่วม

| Member | Student ID | Main contribution |
| :--- | :---: | :--- |
| Mr. Nantawut Panan | `6631501065` | Data preparation, EDA, model training, data visualization, research, slide, report |
