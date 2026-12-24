<p align="center">
  <img src="https://raw.githubusercontent.com/MahdiAlikhah/rishe/main/docs/banner.jpg" alt="ریشه؛ پردازش زبان فارسی با Rust" width="100%">
</p>

<div dir="rtl" align="right">

# ریشه (Rishe)

**پردازش زبان فارسی با یک نصب ساده: یک بسته، بدون وابستگی و بدون دانلود مدل.**

[دموی آنلاین در مرورگر](https://huggingface.co/spaces/MahdiAlikhah/rishe) · [راهنمای مهاجرت از Hazm](https://github.com/MahdiAlikhah/rishe/blob/main/docs/migrating-from-hazm.md)

ریشه متن خام فارسی را به داده‌ی ساخت‌یافته تبدیل می‌کند: متن نرمال‌شده،
توکن‌ها، جمله‌ها، لم‌ها، نشانه‌های اضافه، ریشه و شکل‌های صرفی. یک موتور واحد
برای پایتون و Rust.

## نصب

پایتون:

```bash
pip install rishe
```

Rust:

```bash
cargo add rishe
```

برنامه‌ی خط فرمان:

```bash
cargo install rishe
```

## نسخه‌های پشتیبانی‌شده

این اعداد با نصب و اجرای واقعی روی بسته‌های منتشرشده اندازه‌گیری شده‌اند و
CI در هر push همان‌ها را دوباره بررسی می‌کند.

| | کار می‌کند روی | قدیمی‌تر از آن |
|---|---|---|
| بسته‌ی آماده‌ی پایتون (wheel) | CPython 3.9 تا 3.14 | `pip` نصب را رد می‌کند: `No matching distribution found` |
| Rust با ویژگی‌های پیش‌فرض و `python` | 1.88 و بالاتر | `cargo` رد می‌کند: `icu_collections@2.4.0 requires rustc 1.88` |
| Rust با ویژگی `models` | 1.91 و بالاتر | `cargo` رد می‌کند: `tract@0.23.9 requires rustc 1.91` |

CPython بدون GIL (`3.13t` و `3.14t`) و PyPy بسته‌ی آماده ندارند و پشتیبانی
نمی‌شوند. ساخت از سورس به Rust 1.91 نیاز دارد.

## مقایسه

نصب با `pip install` در یک محیط تازه (ویندوز، پایتون 3.13، دسامبر 2026):

| | ریشه | Hazm 0.12.1 | Shekar 1.8.0 | DadmaTools 2.3.6 |
|---|---|---|---|---|
| نسخه‌های پایتون | **3.9 تا 3.14** | 3.12 تا 3.13 | 3.11 به بالا | 3.11 تا 3.12 |
| تعداد بسته‌های نصب‌شده | **1** | 24 | 11 | 26 وابستگی مستقیم |
| حجم روی دیسک | **30 MB** | 54 MB | 123 MB | اندازه‌گیری نشده |

دقت و سرعت تک‌رشته‌ای روی مجموعه‌های آزمون UD فارسی:

| | ریشه | Hazm 0.12.1 | Shekar 1.8.0 |
|---|---|---|---|
| F1 توکن‌سازی، Seraji / PerDT | **1.0000** / **0.9989** | 0.9810 / 0.9609 | 0.9992 / 0.9976 |
| دقت لم‌سازی، Seraji / PerDT | **0.9557** / **0.9642** | 0.9048 / 0.9009 | 0.8037 / 0.8105 |
| نرمال‌سازی، میلی‌ثانیه برای هر جمله | **0.0018** | 0.1019 | 0.1000 |
| توکن‌سازی، میلی‌ثانیه برای هر جمله | 0.0043 | 0.0058 | 0.0043 |

واژگان ریشه از داده‌های Hazm گرفته شده است، پس مقایسه‌ی لم‌سازی با Hazm مستقل
نیست. روش اندازه‌گیری در [بنچمارک‌ها](https://github.com/MahdiAlikhah/rishe/blob/main/docs/BENCHMARKS.md) آمده است.

**کجا ابزار دیگری مناسب‌تر است:** DadmaTools برای تجزیه‌ی سازه‌ای، و Shekar یا
DadmaTools برای تحلیل احساس. ریشه هیچ‌کدام را ندارد.
برچسب‌زن POS در Shekar 1.7.0 هم روی PerDT بهتر بود (97.39 در برابر 96.80)، ولی روی
Seraji ریشه بهتر است (94.89 در برابر 82.50).

## شروع سریع

```python
import rishe

rishe.normalize("مي كنم")                     # 'می‌کنم'
rishe.tokenize("سلام دنیا")                    # ['سلام', 'دنیا']
rishe.lemmatize("می‌روم")                      # 'رفت'

text = "اون گفت فردا می‌ره کتابخونه و یه کتاب خوب می‌خونه."
rishe.process(text).tokens                     # توکن‌های نرمال‌شده، پایین را ببینید
rishe.process(text).formal_text                # 'آن گفت فردا می‌رود کتابخانه و یک کتاب خوب می‌خواند.'
```

توابع `normalize`، `tokenize` و `lemmatize` هرکدام یک مرحله را انجام می‌دهند
و به هیچ شیئی نیاز ندارند. `process` کل خط لوله را در یک فراخوانی اجرا می‌کند
(نرمال‌سازی، تبدیل محاوره‌ای به رسمی، توکن‌سازی، لم‌سازی، جمله‌بندی و اضافه) و
یک شیء نتیجه برمی‌گرداند که همه‌ی این خروجی‌ها را دارد؛ اگر چند خروجی از یک
اجرا می‌خواهید، یک بار آن را در متغیری نگه دارید:

```python
doc = rishe.process(text)
doc.tokens        # ['آن', 'گفت', 'فردا', 'می‌رود', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'می‌خواند', '.']
doc.lemmas        # ['آن', 'گفت', 'فردا', 'رفت', 'کتابخانه', 'و', 'یک', 'کتاب', 'خوب', 'خواند', '.']
doc.formal_text   # 'آن گفت فردا می‌رود کتابخانه و یک کتاب خوب می‌خواند.'
```

مرحله‌های تک‌نفره‌ی دیگر هم تابع هم‌سطح ماژول دارند: `rishe.sent_tokenize`،
`rishe.mask`، `rishe.keywords` و `rishe.stem`. ساخت `Pipeline()` فقط برای
تنظیم بسته‌های مدل و متدهایی لازم است که تابع هم‌سطح ماژول ندارند
(`conjugate`، `rake`، `textrank`، `spell_correct`).

## امکانات

- نرمال‌سازی، توکن‌سازی واژه و جمله و لم‌سازی.
- ریشه‌یابی، صرف افعال، تصریف، جداسازی پی‌بند، تصحیح املایی و حذف ایست‌واژه.
- تشخیص اضافه و تبدیل نوشتار محاوره‌ای به رسمی.
- تبدیل و تشخیص تاریخ شمسی.
- امبدینگ‌های استاتیک fastText/word2vec و استخراج کلیدواژه.
- بسته‌های اختیاری POS، NER، اضافه‌ی آموخته‌شده و تجزیه‌ی وابستگی که جداگانه دانلود می‌شوند.

## بسته‌های مدل

```bash
rishe hub pull pos-compact
rishe hub pull ner-compact
rishe hub pull ezafe-compact
```

```python
from rishe import Pipeline, hub

pipe = Pipeline(
    pos_pack=hub.path("pos-compact"),
    ner_pack=hub.path("ner-compact"),
    ezafe_pack=hub.path("ezafe-compact"),
)

for token in pipe.pos("کتاب‌های خوب را به دوستانم می‌دهم."):
    print(token.text, token.tag)

for entity in pipe.ner("سرلشگر فیروزآبادی به پادشاه عربستان گفت."):
    print(entity.text, entity.label)
```

نصب پایه به مدل نیاز ندارد؛ بسته‌های مدل فقط وقتی لازم باشند دانلود می‌شوند.

## مستندات

- [راهنمای پایتون](https://github.com/MahdiAlikhah/rishe/blob/main/README.pypi.md)
- [راهنمای Rust](https://github.com/MahdiAlikhah/rishe/blob/main/README.crates.md)
- [API راهنمای](https://github.com/MahdiAlikhah/rishe/blob/main/docs/api.md)
- [CLI راهنمای](https://github.com/MahdiAlikhah/rishe/blob/main/docs/cli.md)
- [کلاس‌های سازگار](https://github.com/MahdiAlikhah/rishe/blob/main/docs/compat.md)
- [راهنمای مهاجرت از Hazm](https://github.com/MahdiAlikhah/rishe/blob/main/docs/migrating-from-hazm.md)
- [دموی آنلاین](https://huggingface.co/spaces/MahdiAlikhah/rishe)
- [بنچمارک‌ها](https://github.com/MahdiAlikhah/rishe/blob/main/docs/BENCHMARKS.md)
- [کارت‌های مدل](https://github.com/MahdiAlikhah/rishe/blob/main/docs/MODEL_CARDS.md)
- [بردارها و جست‌وجوی معنایی](https://github.com/MahdiAlikhah/rishe/blob/main/docs/embeddings.md)
- [فهرست مستندات](https://github.com/MahdiAlikhah/rishe/blob/main/docs/index.md)
- [README انگلیسی](https://github.com/MahdiAlikhah/rishe/blob/main/README.md)

## مجوز

انتشار تحت [Apache-2.0](https://github.com/MahdiAlikhah/rishe/blob/main/LICENSE-APACHE)
یا [MIT](https://github.com/MahdiAlikhah/rishe/blob/main/LICENSE-MIT)، به انتخاب شما.
اطلاعات منابع واژگان در
[NOTICE.md](https://github.com/MahdiAlikhah/rishe/blob/main/NOTICE.md) آمده است.

ساخته‌شده توسط مهدی علی خواه.

</div>
