# GoldLab — مختبر أبحاث كمية لتداول الذهب XAUUSD

مختبر بحثي لاكتشاف واختبار استراتيجيات التداول الآلي على الذهب تمهيداً لتطوير Expert Advisor لمنصة MetaTrader 5.
الأولوية: **استقرار الأداء وحماية رأس المال**، مع قبول احتمال ألا تنجح أي استراتيجية.

> ⚠️ أداة بحثية فقط. لا يتصل المشروع بأي حساب تداول ولا ينفّذ أي صفقة حقيقية ولا يستخدم أي خدمة مدفوعة.

- **التقرير النهائي بالعربية:** [`docs/REPORT_AR.md`](docs/REPORT_AR.md)
- **المنهجية والافتراضات:** [`docs/METHODOLOGY_AR.md`](docs/METHODOLOGY_AR.md)

## ما الذي يحتويه المشروع

| المكوّن | الموقع | الوصف |
|---|---|---|
| محرك الاختبار | `goldlab/engine/backtest.py` | محرك شمعة-بشمعة مُسرَّع بـ numba: القرار عند الإغلاق والتنفيذ عند افتتاح الشمعة التالية، وقف/هدف داخل الشمعة (الوقف أولاً عند الالتباس)، سبريد BID/ASK، عمولة، انزلاق، تبييت (×3 الأربعاء)، حد أدنى للوت وخطوته، هامش وإغلاق قسري، صفقة واحدة فقط في كل وقت |
| البيانات | `goldlab/data/` | منزّل بيانات Dukascopy المجانية (BID+ASK)، بناء الفريمات بتوقيت خادم MT5 (نيويورك+7)، فحص الجودة، مولّد بيانات اصطناعية معزول |
| المؤشرات | `goldlab/indicators.py` | EMA, SMA, ATR, RSI, Bollinger, MACD, ADX, Donchian — كلها سببية (لا تنظر للمستقبل) |
| الاستراتيجيات | `goldlab/strategies/` | 10 استراتيجيات بشبكات إعدادات صغيرة |
| التحقق | `goldlab/validation/` | Walk-Forward، فترة نهائية محجوزة، مونت كارلو، اختبارات ضغط، Deflated Sharpe Ratio |
| خط البحث | `goldlab/research/` | تشغيل البروتوكول الكامل لكل (استراتيجية × فريم) بالتوازي |
| لوحة التحكم | `dashboard/` | لوحة Streamlit عربية متجاوبة مع الجوال |
| الاختبارات | `tests/` | اختبارات وحدات للحسابات ومنع النظر للمستقبل وتسرب البيانات |
| النتائج | `results/real/` و`results/synthetic/` | النتائج الحقيقية والاصطناعية في مجلدين منفصلين تماماً |

## الاستراتيجيات العشر

Donchian Breakout · Failed Breakout · EMA Crossover · RSI Mean Reversion · Bollinger Bands · ATR Breakout ·
MACD · ADX Trend Following · London Session Breakout · New York Session Breakout

الفريمات: M5, M15, M30, H1, H4, D1 (استراتيجيتا الجلسات على الفريمات اللحظية فقط).

## التشغيل

```bash
pip install -r requirements.txt

# 1) البيانات الحقيقية (Dukascopy، مجانية، تحميل مهذّب مع احترام حدود المعدل، يُستأنف تلقائياً)
python scripts/fetch_dukascopy.py --what hourly              # H1/H4/D1 (≈264 ملفاً)
python scripts/fetch_dukascopy.py --what minute_ask_recent   # الشهر الجاري
python scripts/fetch_dukascopy.py --what minute              # M5/M15/M30 (≈3,400 ملف، ساعات)
python scripts/fetch_reference.py                            # مصدر مستقل للمقارنة (Yahoo GC=F)
python scripts/build_data.py [--intraday]                    # بناء الفريمات + تقرير الجودة

# 2) البحث
python scripts/run_research.py --source real [--tfs H1 H4 D1]

# 3) التحقق من المحرك على بيانات اصطناعية (منفصلة تماماً)
python scripts/make_synthetic.py
python scripts/run_research.py --source synthetic
python scripts/engine_validation.py

# 4) الاختبارات
python -m pytest -q

# 5) لوحة التحكم (من جذر المستودع)
streamlit run dashboard/app.py
```

## قواعد ثابتة في الكود

- لا Martingale ولا Grid ولا Averaging Down: صفقة واحدة فقط، والحجم نسبة ثابتة من الرصيد **الحالي** مقسومة على مسافة الوقف.
- لا Look-ahead: كل إشارة تُحسب عند إغلاق الشمعة وتُنفَّذ عند افتتاح التالية؛ ويتحقق اختبار «الاقتطاع» من ذلك لكل استراتيجية.
- لا Data Leakage: اختيار الإعدادات يتم داخل العينة فقط، والفترة النهائية لا تدخل حساب الإشارات أثناء التطوير (اختبار برمجي يفسد بيانات الفترة النهائية ويتحقق أن نتائج التطوير لا تتغير).
- البيانات الاصطناعية تحمل علامة `synthetic` وتُحفظ في مجلدات منفصلة، واللوحة تعرض تحذيراً إذا ظهرت في أي صفحة نتائج.
