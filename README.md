# UrbanInsight — Backend

نظام ذكاء اصطناعي لتحليل المناطق الحضرية من صور الأقمار الصناعية.

---

## المتطلبات الأساسية

قبل أي شيء، تأكد من وجود:

- **Python 3.10 أو أحدث**
  تحقق: `python --version`
- **Git**
  تحقق: `git --version`

---

## خطوات التشغيل

### 1. استنساخ المشروع

```powershell
git clone https://github.com/YOUR_ORG/urbaninsight-backend.git
cd urbaninsight-backend
```

---

### 2. إنشاء البيئة الافتراضية وتثبيت المكتبات

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

> إذا ظهر خطأ عند تثبيت `segmentation-models-pytorch` أو `torch`، شغّل:
> ```powershell
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt
> ```

---

### 3. إعداد ملف البيئة

```powershell
copy .env.example .env
```

افتح `.env` وأضف القيم التالية (اطلبها من مكدد):

```
SUPABASE_URL=https://...
SUPABASE_KEY=...
SUPABASE_BUCKET=urbaninsight-images
JWT_SECRET=...
```

---

### 4. تنزيل الموديلات

نزّل مجلد `models` كاملاً من Google Drive:

🔗 **[رابط الموديلات — Google Drive](https://drive.google.com/drive/folders/1skQDwm6oULfin2wY5lkgKWqzYNKZLSPY)**

بعد التنزيل، ضع المجلد مباشرة بجذر المشروع بهذا الشكل بالضبط:

```
urbaninsight-backend/
├── models/
│   ├── yolo-seg8-building-detection-FR3&4.pt
│   ├── segfromerB2-land_cover-FR4.pth
│   └── U-net-shadow-detection.ckpt
├── api/
├── ml/
└── ...
```

> ⚠️ المجلد `models/` مستبعد من Git عمداً لأن حجمه كبير.
> لا ترفعه على GitHub.

---

### 5. تشغيل السيرفر

```powershell
uvicorn main:app --reload --port 8000
```

عند النجاح ستشوف:

```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

---

### 6. التحقق من التشغيل

افتح المتصفح على:

```
http://localhost:8000/docs
```

يجب أن تشوف Swagger UI بكل الـ endpoints.

---

## هيكل المشروع

```
urbaninsight-backend/
│
├── api/
│   ├── routes/          # endpoints (images, hitl, auth, reports)
│   ├── services/        # business logic (analysis, report_gen)
│   └── schemas/         # Pydantic models
│
├── ml/
│   ├── yolo/            # FR-2/3 — Building Detection
│   ├── segformer/       # FR-4 — Land Use Segmentation
│   ├── unet/            # FR-5 — Shadow Detection
│   ├── ray_casting/     # FR-5 — Height Estimation
│   └── OSM/             # FR-6 — Building Function Classification
│
├── repositories/        # Supabase DB queries
├── utils/               # geo, storage, solar, supabase_client
├── workers/             # Celery tasks (معطّل مؤقتاً)
├── models/              # ⚠️ لا يُرفع على Git — نزّله من Drive
│
├── main.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## الـ Endpoints المتاحة حالياً

| Method | Endpoint | الوصف |
|--------|----------|-------|
| `POST` | `/api/auth/register` | تسجيل مستخدم جديد |
| `POST` | `/api/auth/login` | تسجيل الدخول |
| `POST` | `/api/images` | رفع صورة GeoTIFF وبدء التحليل |
| `GET`  | `/api/images` | جلب كل صور المستخدم |
| `GET`  | `/api/images/{id}/status` | حالة التحليل والـ progress |
| `GET`  | `/api/images/{id}/results` | نتائج التحليل كاملة |
| `GET`  | `/api/images/{id}/issues` | قائمة HITL issues |
| `POST` | `/api/issues/{id}/resolve` | حل HITL issue |
| `POST` | `/api/images/{id}/finalize` | إنهاء المراجعة وتوليد التقرير |

---

## ملاحظات مهمة للـ Frontend

**صيغة الصورة المقبولة:** GeoTIFF فقط (`.tif` أو `.tiff`)
PNG و JPG مرفوضان لأنهما بدون بيانات جغرافية.

**Flow التحليل:**
```
POST /api/images  →  status: "processing"
        ↓  (انتظر حتى يتغير الـ status)
GET /api/images/{id}/status  →  status: "needs_review" | "completed"
        ↓  إذا "needs_review"
GET /api/images/{id}/issues  →  قائمة المشاكل للمراجعة
POST /api/issues/{id}/resolve  →  حل كل مشكلة
POST /api/images/{id}/finalize  →  توليد التقرير النهائي
        ↓  إذا "completed" مباشرة
GET /api/images/{id}/results  →  النتائج كاملة
```

**Polling:** استخدم `GET /api/images/{id}/status` كل 3-5 ثوانٍ لتتبع الـ progress (0-100).

---

## مشاكل شائعة

**`ModuleNotFoundError: No module named 'api'`**
تأكد إنك شغّلت `uvicorn` من جذر المشروع (المجلد اللي فيه `main.py`)، مو من داخل مجلد فرعي.

**`Error loading .env`**
تأكد إن ملف `.env` موجود بجذر المشروع (وليس `.env.example` فقط).

**`FileNotFoundError: models/...`**
الموديلات غير موجودة — ارجع لـ [الخطوة 4](#4-تنزيل-الموديلات).

---

## التواصل

أي مشكلة في الإعداد أو الـ endpoints، تواصل معي.
