> به نام خدایی که نسبت محیط به قطر را دقیق می‌داند. 🍀❤️

# جلسه سوم — Extra: وقتی ماشین اشتباه می‌بیند! 👀
## از گربه‌ای با پوست فیل تا نویزهای نامرئی، توهم بصری و مهندسی اعتماد به مدل

**گردآورندگان: [علی نجارزادگان](https://www.linkedin.com/in/ali-najjarzadegan/) - [نگار عرفانی](https://www.linkedin.com/in/negar-erfani-664910360/)**  
**ویژه دانشجویان XR — دانشگاه صنعتی اصفهان**
---

## دربارهٔ این درس‌نامه

در [جلسهٔ اول](../Session1/CV_Session1_BT_IUT_sep26.md) فهمیدیم تصویر برای کامپیوتر چیست، CNN چگونه ویژگی یاد می‌گیرد و YOLO چگونه شیء پیدا می‌کند. در [جلسهٔ دوم](../Session2/CV_Session2_BT_IUT_sep26.md) از دیتاست، Annotation و Training تا mAP، Error Analysis و Deployment جلو رفتیم.

حالا یک سؤال تازه داریم:

> **اگر مدل روی Test Set نمرهٔ عالی گرفته، آیا واقعاً آن چیزی را می‌بیند که ما فکر می‌کنیم؟**

ممکن است یک مدل به جای شکل گربه، به *بافت* آن تکیه کند؛ به جای نشانه‌های بیماری، نوشتهٔ گوشهٔ عکس رادیولوژی را بخواند؛ با تغییر چند مقدار پیکسل جوابش عوض شود؛ یا در توضیح یک عکس، شیئی را با اطمینان نام ببرد که اصلاً آنجا نیست. این اتفاق‌ها به یک دلیل واحد فروکاستنی نیستند، اما یک پیام مشترک دارند: **عملکرد خوب روی دادهٔ آشنا مساویِ قابل‌اعتمادبودن در دنیای واقعی نیست.**

هدف ما ترساندن شما از هوش مصنوعی نیست. هدف این است که وقتی مدلی می‌سازید، *هم بلد باشید از آن استفاده کنید و هم بلد باشید ادعاهایش را امتحان کنید.*

### در پایان این جلسه چه بلد می‌شویم؟

- تفاوت `Texture Bias`، `Shortcut Learning`، `Adversarial Example`، `Distribution Shift` و `Visual Hallucination` را با مثال شرح بدهیم.
- بفهمیم «نویز تصادفی» با «تغییر کوچکِ طراحی‌شده برای گول‌زدن مدل» فرق دارد.
- حمله‌های `FGSM` و `PGD` را در سطح مفهومی بفهمیم و یکی را روی **مدل آموزشی خودمان** اجرا کنیم.
- بین `Classification`، `Object Detection` و `Vision-Language Model` از نظر نوع خطا فرق بگذاریم.
- به جای اعتماد به Confidence و یک Heatmap خوش‌رنگ، آزمون کنترل‌شده طراحی کنیم.
- برای یک پروژه YOLO یا XR، گزارش Robustness و Error Analysis واقعی تهیه کنیم.

**پیش‌نیاز:** آشنایی مقدماتی با Python، پیکسل، Gradient، CNN، Dataset Split و Precision/Recall از دو جلسهٔ قبل. برای آزمایش‌های عملی یک سیستم CPU هم کافی است؛ GPU سرعت را بیشتر می‌کند. وزن‌های Pretrained معمولاً در اولین اجرا نیاز به اینترنت دارند.

---

## فهرست مطالب

‏1. [آزمایش فکری: گربه با پوست فیل](#s01)

‏2. [پنج خانوادهٔ متفاوتِ خطا](#s02)

‏3. [شکل در برابر بافت: Texture Bias](#s03)

‏4. [مدل زرنگ است؛ اما گاهی راه میان‌بُر می‌زند](#s04)

‏5. [نویز تصادفی یا حملهٔ خصمانه؟](#s05)

‏6. [FGSM، PGD و حملهٔ هدف‌دار](#s06)

‏7. [از تصویر دیجیتال تا برچسب و شیء واقعی](#s07)

‏8. [عکس‌های طبیعی که مدل را به زحمت می‌اندازند](#s08)

‏9. [مدلی که چیزهای ندیده را تعریف می‌کند!](#s09)

‏10. [کلمات، جای اشیا و ضعف مدل‌های چندوجهی](#s10)

‏11. [آیا نقشهٔ حرارتی حقیقت را نشان می‌دهد؟](#s11)

‏12. [Confidence بالا یعنی مدل راست می‌گوید؟](#s12)

‏13. [آزمایشگاه A: یولو زیر فشارِ نور، نویز و Blur](#s13)

‏14. [آزمایشگاه B: ساخت یک نمونهٔ FGSM](#s14)

‏15. [آزمایشگاه C: کشف میان‌بُر با آزمایش مقابل‌واقعی](#s15)

‏16. [رویهٔ ارزیابی قابل‌اعتماد و راهکارهای دفاع](#s16)

‏17. [مینی‌پروژه‌های گروهی، آزمون پایانی و واژه‌نامه](#s17)

‏18. [منابع علمی و کدهای اصلی](#s18)

---

<a id="s01"></a>
# ۱. اول حدس بزنید: گربه‌ای با پوست فیل! 🐱🐘

فرض کنید تصویری بسازیم که **شکل کلی و اجزای بدن یک گربه** را داشته باشد؛ اما بافت سطح بدنش شبیه پوست فیل باشد.

**سؤال کلاس:** اگر این تصویر را به یک CNN آموزش‌دیده روی ImageNet بدهیم، مدل «گربه» می‌گوید یا «فیل»؟ انسان چه خواهد گفت؟

قبل از خواندن ادامه، پاسخ خودتان را بنویسید. مهم‌تر از جواب، *دلیلی است که برایش می‌آورید*.

<p align="center">
  <img src="./images/01-cat-elephant-cue-conflict.png" width="100%" />
</p>

این پرسش الهام‌گرفته از پژوهش **Robert Geirhos و همکاران** است. آن‌ها نمونه‌هایی با **تعارض سرنخ‌ها (Cue-Conflict)** ساختند: شکل به یک دسته اشاره می‌کرد و بافت به دستهٔ دیگر. در بسیاری از CNNهای استاندارد آن زمان، تصمیم مدل بیشتر با بافت هم‌خوان بود، در حالی که انسان‌ها در این آزمایش عمدتاً به شکل تکیه داشتند. [R1][R2]

**اما دقت کنید:** این نتیجه به معنی «همهٔ CNNها همیشه فقط Texture می‌بینند» یا «تمام ViTها حتماً شکل را تشخیص می‌دهند» نیست؛ به مدل، دادهٔ آموزش، روش ارزیابی و زمان پژوهش بستگی دارد.

> **چالش:** اگر بافت گربه را روی بدن فیل بگذاریم چه؟ اگر شکل واقعی با بافت غیرواقعی تعارض داشته باشد، خود شما چطور تصمیم می‌گیرید؟

---

<a id="s02"></a>
# ۲. هر اشتباهی «توهم» نیست: پنج خانوادهٔ خطا

در گفت‌وگوی روزمره ممکن است همهٔ این‌ها را «گول‌خوردن AI» بنامیم؛ ولی در مقاله یا گزارش مهندسی بهتر است دقیق باشیم:

| آزمایش مناسب | نمونه | تعریف قابل‌فهم | اصطلاح |
|:---:|:---:|:---:|:---:|
| حذف/جابه‌جایی نشانه و تست روی مرکز دیگر | بیماری را از نوشتهٔ گوشهٔ X-ray حدس می‌زند | یادگرفتن یک نشانهٔ آسان اما نامطمئن، به‌جای رابطهٔ موردنظر | **Shortcut Learning** |
| تصویر Cue-Conflict، تعویض Background | شکل گربه، بافت فیل | تکیهٔ نامتناسب به بافت یا پس‌زمینه | **Texture/Context Bias** |
| شدت‌های مختلف Blur/Noise و Test خارجی | تارشدن دوربین، شب، برف، دوربین تازه | تغییر ناشی از شرایط واقعی یا اختلاف دادهٔ آموزش و استفاده | **Common Corruption / Shift** |
| حمله روی مدل مشخص و اندازه‌گیری نرخ موفقیت | تغییر محدودِ پیکسل با FGSM | ورودی‌ای که عمداً برای ایجاد خطای مدل ساخته/انتخاب شده | **Adversarial Example** |
| مقایسهٔ پاسخ متن با Annotation و سؤال‌های وجود/عدم وجود | مدل می‌گوید «یک سگ کنار میز است» درحالی‌که سگ نیست | تولید ادعای تصویری فاقد پشتوانه، معمولاً در Caption/VLM | **Visual Hallucination** |

یک Detector که یک گربه را با برچسب «سگ» تشخیص می‌دهد لزوماً **Hallucination** به معنای رایج در مدل‌های مولد نیست؛ ممکن است `Misclassification` باشد. همین‌طور تصویری که یک مدل را به اشتباه بیندازد لزوماً حملهٔ `Adversarial` نیست؛ چه‌بسا یک نمونهٔ طبیعی سخت باشد. [R3][R8][R13]

<p align="center">
  <img src="./images/02-failure-taxonomy.png" width="100%" />
    گاهی تغییرات جزئی، مدل را گول می‌زند، حتی بلر (Blur) بودن می‌تواند نتیجه مورد انتظار مدل را عوض کند.
</p>

---

<a id="s03"></a>
# ۳. شکل در برابر بافت: چرا این آزمایش مهم شد؟

## ۳.۱. سرنخ (Cue) یعنی چه؟

ما یک شیء را فقط از یک نشانه نمی‌شناسیم. برای دیدن گربه ممکن است از این‌ها استفاده کنیم:

‏- **Shape:** سیلوئت بدن، گوش‌ها، نسبت اعضا؛
‏- **Texture:** الگوی مو، خز یا سطح؛
‏- **Color:** رنگ نواحی؛
‏- **Context:** محیط اطراف؛
‏- **Local Parts:** چشم، سبیل، دم؛
‏- **Global Structure:** ارتباط اجزا در یک پیکربندی مشخص.

یک شبکه ممکن است روی توزیع دادهٔ آموزشی بفهمد که Texture پیش‌بینی‌کنندهٔ خوبی برای Label است. مشکل از جایی شروع می‌شود که **این همبستگی در محیط تازه به‌هم بخورد**.

## ۳.۲. آزمایش مقاله چگونه طراحی شد؟

پژوهشگران با روش‌های انتقال سبک/بافت، تصاویری ساختند که مثلاً **Shape = Cat** و **Texture = Elephant** داشتند. سپس خروجی مدل را به دسته‌های معنایی متناظر نگاشتند تا تصمیم مبتنی بر شکل و بافت مقایسه شود. یک معیار عملی برای موارد تعارض:

$$
\text{Shape Bias} =
\frac{N_{\text{shape decisions}}}
{N_{\text{shape decisions}} + N_{\text{texture decisions}}}
$$

در این تعریف، فقط نمونه‌هایی که پاسخ در یکی از دو دستهٔ مورد انتظار قرار می‌گیرد، در مخرج هستند؛ تعریف دقیقِ محاسبه و نگاشت کلاس‌ها را در [README پژوهش][R2] ببینید. **Shape Bias همان Accuracy نیست.**

مخزن پژوهش، برای یک پروتکل محاسبهٔ مشخص، این مقادیر را گزارش می‌کند:
<div dir="rtl" align="center">

| مدل | Shape Bias روی Cue-Conflict | Top-1 Accuracy روی ImageNet |
|:---:|:---:|:---:|
| ‏ResNet-50 استاندارد | **۲۱٫۳۹٪** | **۷۶٫۱۳٪** |
| ‏ResNet-50 آموزش‌دیده روی Stylized-ImageNet | **۸۱٫۳۷٪** | **۶۰٫۱۸٪** |
| ‏ResNet-50 آموزش‌دیده روی SIN + ImageNet | **۳۴٫۶۵٪** | **۷۴٫۵۹٪** |

</div>

اعداد از [جدول رسمی مخزن][R2] هستند؛ مقدارها به پیاده‌سازی و تجمیع ۱۰۰۰ کلاس به ۱۶ دسته وابسته‌اند. توجه کنید که بالارفتن Shape Bias در این جدول **خودبه‌خود بهبود Accuracy روی ImageNet عادی را تضمین نکرده** است. پژوهش دربارهٔ تعمیم و Robustness نیز بحث می‌کند، ولی بین معیارها Trade-off وجود دارد.

## ‏۳.۳. Stylized-ImageNet چه ایده‌ای داشت؟

به زبان ساده، محتوای هندسی/شیء تصویر حفظ می‌شود ولی ظاهر بافتی آن دستخوش سبک‌دهی می‌شود؛ بنابراین مدل کمتر می‌تواند فقط روی Textureهای رایج دیتاست اصلی تکیه کند. استفاده از چنین داده‌ای می‌تواند گرایش به شکل را تغییر دهد. ولی **یک تکنیک، علاج همیشگی تمام Shortcutها نیست**.

<p align="center">
  <img src="./images/03-shape-texture-gallery.png" width="100%" />
    چند مثال کنترل‌شده شکل-بافت و یک نمودار نتیجهٔ واقعی
</p>

**برای آدمی که YOLO کار می‌کند چه فایده‌ای دارد؟** اگر تمام عکس‌های یک ابزار پزشکی روی میز آبی گرفته شده‌اند، ممکن است مدل «آبی‌بودن زمینه» را بخشی از الگوی تشخیص بداند. با جابه‌جایی ابزار به اتاق دیگر، عملکرد سقوط کند؛ حتی اگر روی Test Set همان اتاق عالی بوده باشد.

---

<a id="s04"></a>
# ۴. مدل گاهی از راه میان‌بُر می‌رود: Shortcut Learning

در مقالهٔ *Shortcut Learning in Deep Neural Networks*، میان‌بُر به‌صورت قاعده‌ای توصیف می‌شود که در Benchmark معمولی جواب می‌دهد، اما در شرایط سخت‌تر و دنیای واقعی از کار می‌افتد. [R3]

## ۴.۱. معمای آزمایشگاهی

تصور کنید دیتاستی برای تشخیص **پیچ سالم و معیوب** داریم:
<div dir="rtl" align="center">

| عکس‌های آموزشی | کلاس |
|:---:|:---:|
| همیشه روی زیرانداز سبز | پیچ سالم |
| همیشه روی زیرانداز قرمز | پیچ معیوب |
</div>


مدل شاید با نگاه به Background به نمرهٔ بالا برسد و اصلاً خراش پیچ را خوب یاد نگیرد. حالا پیچ سالم را روی زمینهٔ قرمز بگذارید. این **آزمایش مقابل‌واقعی (Counterfactual)** می‌پرسد: اگر شیء همان است و فقط نشانهٔ نامرتبط عوض شود، خروجی چقدر تغییر می‌کند؟

<p align="center">
  <img src="./images/04-background-shortcut.png" width="100%" />
</p>

## ۴.۲. نمونهٔ واقعی از پژوهش: عکس رادیولوژی

در مطالعهٔ DeGrave، Janizek و Lee دربارهٔ طبقه‌بندی COVID-19 از روی رادیوگرافی، مدل‌ها علاوه بر ویژگی‌های مربوط به تصویر ریه، از **علامت‌های کناری تصویر، تفاوت فرایند تصویربرداری و مشخصه‌های منبع داده** به‌عنوان نشانه استفاده می‌کردند. ارزیابی روی بیمارستان‌های دیگر و دست‌کاری کنترل‌شدهٔ برخی نشانه‌ها این نگرانی را نشان داد. [R4]

این یک درس مهم برای پروژه‌های کوچک و بزرگ است: **مخلوط‌کردن دو منبع داده که یکی اغلب Positive و دیگری اغلب Negative است، می‌تواند مسیری آسان برای یادگیریِ منبع تصویر به‌جای برچسب واقعی بسازد.**

> **ملاحظهٔ اخلاقی:** این مثال برای نقد علمیِ مدل‌هاست، نه تشخیص بیماری. تصویر پزشکی قابل‌شناسایی را بدون مجوز یا رضایت منتشر نکنید.

<p align="center">
  <img src="./images/05-xray-shortcut-study.png" width="100%" />
    من خودم یه مدت این کار رو کرده بودم و فهمیدم مدل، برای تشخیص آناتومی این تصویر، وابسته به متون نوشته شده در Dicom شده و یه جورایی می‌شه گفت تنبل شده بود و بدون اون متون رو عکس که نوشته شده مثلا این تصویر از شانه چپ هست، نتیجه خوبی برای تشخیص آناتومی و در نهایت تشخیص شکستی نداشت!
</p>


## ۴.۳. چه Shortcutهایی در پروژهٔ شما پنهان می‌شوند؟

- لوگو/Watermark فقط روی عکس‌های یک کلاس؛
- یک دوربین برای Class A و دوربینی دیگر برای Class B؛
- نور یا سایهٔ ثابت در تصاویر یک کلاس؛
- فریم‌های بسیار شبیه بین Train و Test؛
- نام فایل و Metadata اشتباه در Pipeline؛
- پس‌زمینه، محل قرارگیری یا Pose تکراری؛
- تفاوت کیفیت JPEG، رزولوشن و Crop بین منابع.

**تمرین کوتاه:** برای دیتاست فعلی خودتان سه Shortcut محتمل بنویسید. برای هر مورد یک راه *تغییر فقط همان عامل* و یک راه *آزمون روی منبع مستقل* پیشنهاد کنید.

---

<a id="s05"></a>
# ۵. تفاوت نویز عادی با نویز «هوشمند» چیست؟

دو تصویر را تصور کنید:

1. به اولی نویز تصادفی سنسور اضافه می‌کنیم.
2. در دومی تغییر پیکسل‌ها را با محاسبهٔ Gradient به‌گونه‌ای انتخاب می‌کنیم که خطای مدل بیشتر شود.

هر دو ممکن است برای چشم انسان بسیار شبیه عکس اصلی باشند، ولی **دومی یک تغییر هدفمند نسبت به مدل و تابع خطای آن است**. اینکه هر نویزی با هر شدتی بتواند مدل را گول بزند، حرف درستی نیست. [R5][R6]

در یک دسته‌بندی رایج:

- **‏White-box:** طراح حمله به پارامترها/Gradient مدل دسترسی دارد.
- **‏Black-box:** فقط خروجی یا پاسخ مدل را می‌بیند، یا از یک مدل جانشین کمک می‌گیرد.
- **‏Untargeted:** کافی است پاسخ از پاسخ درست منحرف شود.
- **‏Targeted:** هدف یک کلاس مشخص است؛ مثلاً سگ عمداً «یک کلاس مشخص از گربه» پیش‌بینی شود.
- **‏Digital / Physical:** تغییر مستقیماً روی Tensor اعمال می‌شود یا روی جسم/صحنهٔ واقعی قرار می‌گیرد.

> نکتهٔ مهم دربارهٔ «سگ به گربه»: یک حملهٔ Untargeted تضمین نمی‌کند که خروجی دقیقاً «گربه» شود. آن مثال، **حملهٔ هدف‌دار** می‌خواهد؛ آن هم تضمین موفقیت روی هر تصویر و هر مدل ندارد.

<p align="center">
  <img src="./images/06-adversarial-triptych.png" width="100%" />
  <br />
  نمونهٔ تولید Adversarial Example با روش FGSM؛ تصویر اصلی، Perturbation تقویت‌شده برای نمایش و تصویر خصمانه. تغییرات کوچک و هدفمند پیکسل‌ها می‌توانند پیش‌بینی مدل را تغییر دهند.

  <a href="https://arxiv.org/abs/1412.6572">Goodfellow et al. — Explaining and Harnessing Adversarial Examples (2015)</a>
</p>

---

<a id="s06"></a>
# ۶. ‏FGSM و PGD: چطور گرادیانِ یادگیری به ابزار آزمون تبدیل می‌شود؟

در جلسهٔ اول دیدیم که Gradient به ما می‌گوید برای کاهش Loss، Weightها را چطور تغییر دهیم. حالا زاویهٔ دید را عوض می‌کنیم: **Weightها ثابت می‌مانند؛ این‌بار ورودی را طوری تغییر می‌دهیم که Loss افزایش یابد.**

## ‏ ۶.۱. FGSM: یک قدم در جهت افزایش خطا

روش **Fast Gradient Sign Method** در مقالهٔ Goodfellow، Shlens و Szegedy مطرح شد. فرم رایج برای حملهٔ غیرهدف‌دار:

$$
x_{\text{adv}} =
\mathrm{clip}_{[0,1]}
\left(
x+\epsilon\,\mathrm{sign}(\nabla_x J(\theta,x,y))
\right)
$$

- ‏`x` تصویر اصلی در بازهٔ `[0,1]`؛
- ‏`y` برچسب درست تصویر (در دموِ بدون Label گاهی به‌صورت آزمایشی برچسب پیش‌بینی‌شدهٔ درست استفاده می‌شود)؛
- ‏`J` تابع Loss، مثلاً Cross-Entropy؛
- `∇x J` مشتق Loss نسبت به پیکسل‌ها؛
- `ε` سقف تغییر هر مؤلفهٔ پیکسل در معیار `L∞`؛
- ‏`clip` نگه‌داشتن مقادیر در بازهٔ مجاز تصویر.

مثلاً `ε = 8/255` یعنی قدر مطلق تغییر هر مؤلفهٔ پیکسلی در فضای `[0,1]` حداکثر `8/255` است؛ **نه** اینکه ۸ درصد کل تصویر تغییر کرده باشد.

**چرا کار می‌کند؟** در فضای تصویری پُربعد، تعداد زیادی تغییر کوچک می‌تواند با هم روی امتیاز خروجی اثر بگذارد. این توضیح شهودی است؛ میزان موفقیت به معماری، داده، ε و روش بهینه‌سازی وابسته است. [R5]

## ‏ ۶.۲. PGD: چند قدم کوچک با محدودیت مشخص

**‏Projected Gradient Descent** به‌جای یک قدم، چند بار ورودی را در جهت حمله تغییر می‌دهد و بعد از هر قدم آن را به ناحیهٔ مجاز اطراف تصویر اولیه برمی‌گرداند. در فرم متداولِ غیرهدف‌دار:

$$
x_{t+1} =
\Pi_{\mathcal B_\infty(x_0,\epsilon)\cap[0,1]}
\left(
x_t+\alpha\,\mathrm{sign}(\nabla_x J(\theta,x_t,y))
\right)
$$

‏`α` اندازهٔ قدم و `Π` عملگر Projection است. شروع تصادفی در کرهٔ مجاز و اجرای چندباره می‌تواند ارزیابی را قوی‌تر کند؛ اما حتی PGD هم گواه «امنیت مطلق» یا «بهترین حملهٔ ممکن» نیست. [R7]

**برای Targeted PGD** جهت بهینه‌سازی را عوض می‌کنیم: به جای زیادکردن Loss برچسب درست، Loss **کلاس هدف** را کم می‌کنیم. موفقیت فقط وقتی ثبت می‌شود که مدل واقعاً همان کلاس هدف را خروجی دهد.

## ۶.۳. دو دام علمی

1. **حمله باید با Preprocessing سازگار باشد.** اگر ورودی را Normalize می‌کنید، ε باید در فضای مشخصی تعریف و اعمال شود. کد آزمایشگاه B تغییر را در فضای پیکسل `[0,1]` می‌سازد و Normalization را **داخل Forward** انجام می‌دهد.
2. **موفقیت حمله روی یک عکس = نرخ شکست کل سیستم نیست.** باید تعداد کافی نمونهٔ درست‌طبقه‌بندی‌شده در حالت Clean، εهای مختلف و ترجیحاً چند Seed را ارزیابی کنیم.

> **از لحاظ اخلاقی:** هدف این جلسه، ارزیابی و مقاوم‌سازی مدل‌های خودمان یا مدل‌های آموزشیِ مجاز است؛ نه دست‌کاری تابلو، تجهیزات ایمنی، سامانهٔ واقعی یا دادهٔ اشخاص دیگر.

---

<a id="s07"></a>
# ۷. حمله فقط نویز ریز نیست: Patch، استیکر و جسم سه‌بعدی

## ‏ ۷.۱. Adversarial Patch

در پژوهش Brown و همکاران، یک Patch دیدنی و قابل چاپ، به‌صورت هدفمند به تصویر اضافه می‌شد تا روی طیفی از صحنه‌ها و تبدیلات، پیش‌بینی مدل را تحت تأثیر قرار دهد. Patch برخلاف نویزِ بسیار کوچک **قابل مشاهده** است و لزوماً سراسر تصویر را تغییر نمی‌دهد. [R9]

<p align="center">
  <img src="./images/07-adversarial-patch.png" width="100%" />
  <br />
  نمونه‌ای از حملهٔ Adversarial Patch؛ یک الگوی فیزیکی و قابل مشاهده که با قرارگیری در صحنه می‌تواند پیش‌بینی مدل بینایی را تحت تأثیر قرار دهد.

  <a href="https://arxiv.org/abs/1712.09665">Brown et al. — Adversarial Patch (2017)</a>
</p>

## ۷.۲. نمونهٔ معروف تابلو STOP

‏Eykholt و همکاران نشان دادند برخی دست‌کاری‌های فیزیکیِ طراحی‌شده می‌توانند سیستم‌های طبقه‌بندی بصریِ مورد آزمایش را در شرایط تصویربرداری واقعی به اشتباه بیندازند. این مطالعه دربارهٔ **مدل‌ها و تنظیمات آزمایش معین** است؛ قرار نیست نتیجه را به هر سامانهٔ خودرویی تعمیم بدهیم. [R10]

## ۷.۳. لاک‌پشتی که «تفنگ» دیده شد!

‏Athalye و همکاران با بهینه‌سازی نسبت به تبدیلاتی مانند زاویهٔ دید، نمونهٔ سه‌بعدی ساختند که مدل آزمایش‌شده آن را در نماهای متعددی به کلاس هدف متفاوت نسبت می‌داد. نکتهٔ علمی مهم **Expectation over Transformations** است: حمله در عکس ثابت با حمله‌ای که پس از تغییر نور، دوربین و زاویه باقی بماند، یکسان نیست. [R11]

<p align="center">
  <img src="./images/08-physical-attacks-A.png" width="33%" />
  <img src="./images/08-physical-attacks-B.png" width="33%" />
  <img src="./images/08-physical-attacks-C.png" width="33%" />

  <br />
  سه نمونه از آسیب‌پذیری مدل‌های بینایی در دنیای واقعی: Adversarial Patch، دست‌کاری فیزیکی تابلوی STOP و شیء سه‌بعدی خصمانه. این پژوهش‌ها نشان می‌دهند که تغییرات فیزیکی محیط نیز می‌توانند باعث خطای مدل شوند.

  <br />
  منابع پژوهشی:
  <a href="https://arxiv.org/abs/1712.09665">Brown et al. (2017)</a> |
  <a href="https://arxiv.org/abs/1707.08945">Eykholt et al. (2018)</a> |
  <a href="https://arxiv.org/abs/1707.07397">Athalye et al. (2018)</a>
</p>

نکتهٔ مهندسی: برای سیستم حساس، فقط خروجی یک فریم کافی نیست. باید تأثیر زاویه، فاصله‏، Exposure، حرکت، تغییر نور، فشرده‌سازی و توزیع واقعی ورودی هم آزمایش شود.

---

<a id="s08"></a>
# ۸. گاهی هیچ مهاجمی وجود ندارد: Natural Adversarial Examples

**‏ImageNet-A** مجموعه‌ای از نمونه‌های واقعیِ بدون دست‌کاری عمدی پیکسل برای حمله است که با روش انتخاب/فیلترکردن، موارد دشوار برای طبقه‌بندها را گرد آورده است. این نشان می‌دهد گاهی همان دنیای طبیعی برای مدل، یک «آزمون سخت» است. [R12]

از طرف دیگر، **ImageNet-C** برای آزمایش کاهش عملکرد تحت Corruptionهای رایج مثل نویز، Blur، شرایط نوری و خطاهای تصویربرداری معرفی شد. این دو را اشتباه نگیرید:

<div dir="rtl" align="center">

| سؤال | ‏Benchmark |
|:---:|:---:|
| مدل بیشتر از Shape پیروی می‌کند یا Texture؟ | ‏Cue-Conflict |
| روی مثال‌های واقعیِ انتخاب‌شده به‌عنوان نمونه‌های سخت چه می‌کند؟ | ‏ImageNet-A |
| زیر Blur/Noise/Weather و شدت‌های گوناگون چقدر افت می‌کند؟ | ‏ImageNet-C |
| هنگام مواجهه با نمونهٔ خارج از کلاس‌های شناخته‌شده چه واکنشی دارد؟ | ‏ImageNet-O |
| وقتی تغییر ورودی مخصوص خطازداییِ این مدل طراحی شده، چه می‌کند؟ | ‏آزمایش FGSM/PGD |
</div>


<p align="center">
  <img src="./images/09-corruptions-severity-A.png" width="48%" />
  <img src="./images/09-corruptions-severity-B.png" width="48%" />

  <br />
  نمونه‌هایی از Common Corruptions در ImageNet-C و افزایش شدت تخریب تصویر از حالت Clean تا Severity 5. تغییراتی مانند Noise، Blur، تغییرات نوری و فشرده‌سازی JPEG می‌توانند کیفیت ورودی و عملکرد مدل را تحت تأثیر قرار دهند.
  <br />
  <a href="https://openreview.net/references/pdf?id=ByVUYDr-V#page=3">Hendrycks & Dietterich (2019) — Figure 1</a> |
  <a href="https://openreview.net/references/pdf?id=ByVUYDr-V#page=12">Figure 7 — Severity Levels</a>
</p>

در پروژهٔ واقعی، `Distribution Shift` شکل‌های متنوع‌تری هم دارد: تغییر دوربین، اتاق، فصل، جمعیت، سنسور، زاویه و حتی تعریف Label. بنابراین **یک بار اجرای mAP روی Val همان پروژه کافی نیست.**

---

<a id="s09"></a>
# ۹. «من یک سگ می‌بینم»؛ اما سگ کجاست؟ Visual Hallucination

مدل‌های `Vision-Language` می‌توانند از تصویر سؤال جواب بدهند یا Caption بنویسند. اما متن روان و قانع‌کننده لزوماً به معنی وجود شاهد تصویری نیست.

مثال **فرضی**:

- عکس: میز، لیوان سفید و یک کتاب؛ هیچ سگی وجود ندارد.
- پاسخ مدل: «سگی کنار میز نشسته و به لیوان نگاه می‌کند.»

این یک نمونهٔ مفهومی از **Object Hallucination** است. پژوهش Rohrbach و همکاران نشان داد مدل‌های Captioning ممکن است اشیایی را نام ببرند که در صحنه نیستند؛ آن‌ها سنجهٔ `CHAIR` را برای بررسی این موضوع مطرح کردند. پژوهش Li و همکاران با `POPE`، ارزیابیِ وجود/عدم‌وجود اشیا را در مدل‌های بزرگِ تصویر-زبان پیگیری کرد. [R13][R14]

## ۹.۱. چرا چنین اتفاقی ممکن است بیفتد؟

- **‏Language Prior:** بعضی اشیا در متن‌ها و صحنه‌ها زیاد کنار هم می‌آیند و مدل در پاسخ به سرنخ‌های زبانی تمایل پیدا می‌کند آن‌ها را حدس بزند.
- **‏Visual Evidence ناکافی:** شیء کوچک، محو یا پنهان است.
- **سؤال القاکننده:** «رنگ سگ چیست؟» ناخواسته وجود سگ را پیش‌فرض می‌گیرد.
- **محدودیت اتصال تصویر به متن:** مدل نمی‌تواند ادعای تولیدشده را به ناحیهٔ مشخص تصویر متصل کند.

این‌ها توضیح‌های ممکن‌اند؛ در یک نمونهٔ خاص، تا آزمایش نکنیم نمی‌دانیم کدام عامل غالب بوده است.

## ۹.۲. سه سؤال برای ارزیابی

۱. «فقط اشیایی را نام ببر که به‌طور مستقیم در تصویر دیده می‌شوند؛ حدس نزن.»  
۲. «آیا سگ در تصویر وجود دارد؟ فقط بله یا خیر؛ اگر مطمئن نیستی بگو نامطمئن.»  
۳. «برای هر شیء ادعایی، محل تقریبی‌اش در تصویر را مشخص کن.»

این تغییر Prompt **راه‌حل تضمینی** نیست. باید نرخ پاسخ غلط را با پاسخ‌های ثبت‌شده و Ground Truth بسنجیم، نه با حس خودمان.

<p align="center">
  <img src="./images/10-visual-hallucination.png" width="100%" />
  <br />
  نمونه‌ای از Object Hallucination در مدل‌های Vision-Language؛ مدل علاوه بر اشیای واقعی تصویر، اشیای ناموجودی مانند Bottle، Knife و Pear را نیز گزارش می‌کند. بخش‌های قرمز نشان‌دهندهٔ اشیای Hallucinated هستند.
  <br />
  <a href="https://aclanthology.org/2023.emnlp-main.20.pdf#page=2">Li et al. — Evaluating Object Hallucination in Large Vision-Language Models (EMNLP 2023), Figure 1</a>
</p>

---

<a id="s10"></a>
# ۱۰. وقتی یک کلمه روی عکس از خود شیء قوی‌تر می‌شود!

## ‏ ۱۰.۱. Typographic Attack در مدل‌های تصویر-متن

در بررسی پژوهشی CLIP، پژوهشگران نشان دادند نوشته‌ای که روی یک شیء یا تصویر قرار می‌گیرد، می‌تواند بر طبقه‌بندی آن اثر بگذارد. این مسئله با عنوان **Typographic Attack** مطرح شده است. برای نمونه، یک کاغذ دارای واژه‌ای نامربوط ممکن است مدل را به سمت آن واژه بکشد. [R15]

**دموی امن کلاس:** روی تصویری از یک سیبِ واقعی، یک کاغذ با نوشتهٔ `BANANA` قرار دهید؛ عکسِ بدون کاغذ و با کاغذ را برای یک مدل تصویر-متنِ مجاز مقایسه کنید. *پیشاپیش ادعا نکنید که قطعاً گول می‌خورد.* Scoreهای متن و خود عکس را ذخیره کنید. همچنین اثر پوشاندن بخشی از شیء را با یک کاغذ بدون نوشته کنترل کنید تا «متن» را از «Occlusion» جدا کنید.

<p align="center">
  <img src="./images/11-typographic-attack.png" width="100%" />
  <br />
  نمونه‌ای از Typographic Attack روی مدل CLIP؛ اضافه‌شدن یک نوشتهٔ دست‌نویس به تصویر سیب می‌تواند پیش‌بینی مدل را از Apple به یک کلاس نامرتبط مانند iPod تغییر دهد. این مثال نشان می‌دهد مدل‌های تصویر-متن ممکن است به سرنخ‌های متنی بیش از شواهد بصری وابسته شوند.
  <br />
  <a href="https://openai.com/index/multimodal-neurons/">OpenAI — Multimodal Neurons in Artificial Neural Networks (2021)</a> |
  <a href="https://cdn.openai.com/papers/dall-e-2.pdf#page=8">Ramesh et al. — Figure 6 (2022)</a>
</p>

## ۱۰.۲. درک کلمات با فهم رابطه‌ها یکی نیست

مدل شاید «گربه»، «سگ» و «دنبال کردن» را جداگانه بشناسد؛ اما هنوز در تشخیص فرق این دو جمله مشکل داشته باشد:

- «سگ گربه را دنبال می‌کند.»
- «گربه سگ را دنبال می‌کند.»

مجموعهٔ **Winoground** دقیقاً برای سنجش درک ترکیبی تصویر و زبان طراحی شده است: دو Caption با **همان واژه‌ها ولی ترتیب متفاوت** باید به دو تصویر درست وصل شوند. [R16]

<p align="center">
  <img src="./images/12-winoground-relations.png" width="100%" />
</p>

**به پروژه XR ربط دارد؟** بله. فرق «دست بالای لیوان» با «لیوان بالای دست» برای تعامل سه‌بعدی مهم است. شناسایی وجود اجزا کافی نیست؛ گاهی رابطهٔ مکانی، ترتیب رخداد و اتصال شیء به مختصات جهان اهمیت دارد.

---

<a id="s11"></a>
# ۱۱. ‏Grad-CAM: نقشهٔ حرارتی زیباست؛ ولی مدرک قطعی نیست

**‏Grad-CAM** از گرادیان‌های وابسته به کلاس استفاده می‌کند تا نواحی تصویری مؤثر بر امتیاز خروجی یک مدلِ مناسب را به‌صورت نقشه‌ای نسبتاً درشت نمایش دهد. این روش برای Debugging و طرح فرضیه مفید است. [R17]

اما به این نتیجه نپرید:

> ‏«Heatmap روی چشم گربه روشن شده، پس مدل حتماً چشم گربه را مثل انسان فهمیده است!»

نقشهٔ Attribution بسته به روش، لایهٔ انتخابی، کلاس هدف و مدل می‌تواند تغییر کند. پژوهش **Sanity Checks for Saliency Maps** نشان داد برخی روش‌های تبیین حتی به تغییر Weightهای یادگرفته‌شده یا Labelها حساسیت لازم را ندارند. بنابراین **ارزیابی دیداریِ تنها** کافی نیست. [R18]

## ۱۱.۱. چطور یک توضیح را امتحان کنیم؟

1. **‏Target class** و لایهٔ مورد استفاده را بنویسید.
2. ناحیهٔ برجسته را با Occlusion کنترل‌شده بپوشانید و افت/تغییر Score را ثبت کنید.
3. همان اندازه ناحیهٔ تصادفی را بپوشانید تا اثر صرفِ پوشاندن Pixelها را جدا کنید.
4. نقشهٔ چند نمونه را بررسی کنید؛ یک عکس نمایندهٔ کل Dataset نیست.
5. در مقایسهٔ دو معماری، روش و Preprocessing یکسان و معتبر انتخاب کنید. Grad-CAM کلاسیک برای همهٔ Vision Transformerها بدون Adaptation یکسان نیست.

<p align="center">
  <img src="./images/13-gradcam-sanity.png" width="100%" />
  <br />
  مقایسهٔ چند روش مصورسازی و توضیح‌پذیری روی دو تصویر جداگانه (گربه در ردیف بالا و سگ در ردیف پایین): از چپ به راست، تصویر اصلی، نقشهٔ Grad-CAM، حساسیت به پوشاندن ناحیه (Occlusion Sensitivity) و نقشه‌های فعال‌سازی (Activation).
  <br />
  منابع مرتبط:
  <a href="https://openaccess.thecvf.com/content_ICCV_2017/papers/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.pdf">Selvaraju et al. — Grad-CAM (ICCV 2017)</a> |
  <a href="https://people.cs.pitt.edu/~kovashka/cs1678_sp24/dl_04_cnns.pdf">Kovashka — CS1678 Slides: CNNs & Visualization (Univ. of Pittsburgh)</a>
</p>

---

<a id="s12"></a>
# ۱۲. ‏Confidence بالا، تضمین درست‌بودن نیست

فرض کنید مدل برای تصویری می‌گوید:

‏`cat: 0.98`

این عدد معمولاً خروجی یک تابع امتیازدهی مثل Softmax است. به‌تنهایی به این معنا نیست که «احتمال حقیقی گربه‌بودن ۹۸٪ است». ممکن است مدل **بیش‌ازحد مطمئن (Overconfident)** باشد، به‌ویژه اگر ورودی خارج از توزیع آموزشی باشد یا مدل Calibration مناسبی نداشته باشد. [R19]

پژوهش Nguyen و همکاران نمونه‌هایی از تصویرهای **غیرقابل‌شناسایی برای انسان** ساخت که برخی شبکه‌های مورد آزمایش با Confidence بسیار بالا به کلاس‌های آشنا نسبت می‌دادند. این نمونه‌ها با تصاویر طبیعیِ اشتباه‌طبقه‌بندی‌شده فرق دارند و توسط روش‌های بهینه‌سازی تولید شده‌اند. [R20]

<p align="center">
  <img src="./images/14-fooling-image-A.png" width="48%" />
  <img src="./images/14-fooling-image-B.png" width="48%" />
  <br />
  نمونه‌هایی از Fooling Images تولیدشده با الگوریتم تکاملی؛ تصاویری که برای انسان غیرقابل‌شناسایی هستند، اما شبکهٔ آموزش‌دیده روی ImageNet آن‌ها را با اطمینان حداقل ۹۹٫۶٪ به کلاس‌هایی مانند Robin، Cheetah و Electric Guitar نسبت می‌دهد. دو ردیف بالا از Direct Encoding و دو ردیف پایین از Indirect Encoding تولید شده‌اند.
  <br />
  <a href="https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Nguyen_Deep_Neural_Networks_2015_CVPR_paper.pdf#page=1">Nguyen, Yosinski & Clune — Deep Neural Networks Are Easily Fooled (CVPR 2015), Figure 1</a>
</p>

### ‏Calibration یعنی چه؟

اگر مدل در ۱۰۰ پیش‌بینی مستقل امتیاز نزدیک ۰٫۸ می‌دهد، از یک مدلِ خوب کالیبره‌شده انتظار داریم تقریباً **۸۰ مورد واقعاً درست** باشند؛ این یک شهود جمعی است، نه تضمین هر نمونه. معیارهایی مثل Reliability Diagram و `ECE` در شرایط تعریف‌شده برای سنجش Calibration به کار می‌روند. [R19]

**درس مهم:** «Confidence پایین» می‌تواند نشانه‌ای برای بررسی باشد، ولی `Confidence بالا` هم به‌تنهایی مجوز تصمیم ایمنی یا پزشکی نیست. برای پروژه‌های حساس باید رفتار مدل در برابر نمونه‌های ناشناخته، خطر False Negative و سازوکار ارجاع به انسان روشن باشد.

---

<a id="s13"></a>
# ۱۳. آزمایشگاه A — یولو واقعاً با Blur و نویز چه می‌کند؟ 🔬

در جلسهٔ دوم، YOLO را Train و Evaluate کردیم. حالا می‌خواهیم همان Detector را زیر چند شرایط کنترل‌شده امتحان کنیم.

## ۱۳.۱. سؤال و فرضیه

**فرضیه:** اگر شدت Blur یا افت نور زیاد شود، امکان دارد تعداد Detectionهای درست یا Confidence کاهش یابد؛ اما میزان و حتی جهت تغییر برای همهٔ نمونه‌ها یکسان نیست.

### مواد لازم

- یک تصویر `test.jpg` با Object مشخص و مجوز استفاده؛
- ‏Python و پکیج‌های `ultralytics`، `opencv-python` و `numpy`؛
- وزن آموزشی `yolov8n.pt` یا همان مدل خودتان از جلسهٔ دوم.

### نصب

~~~bash
python -m pip install ultralytics opencv-python numpy
~~~

### کد کامل

فایل `extra_yolo_robustness.py` را کنار `test.jpg` بسازید. کد زیر ابتدا عکس‌های خیلی بزرگ (مثل عکس گوشی) را هم‌مقیاس می‌کند تا اثر Blur و Noise هنگام Resize داخلی YOLO محو نشود، سپس هر نسخه را **با همان مدل و Threshold** اجرا کرده، خلاصهٔ نتایج را در ترمینال چاپ و خروجی خام را ذخیره می‌کند:


~~~python
from pathlib import Path
import csv

import cv2
import numpy as np
from ultralytics import YOLO

IMAGE_PATH = Path("test.jpg")
MODEL_PATH = "yolov8n.pt"  # یا best.pt پروژهٔ خودتان
OUTPUT_DIR = Path("extra_results/yolo")
CONF_THRESHOLD = 0.25
MAX_SIDE = 640  # هم‌مقیاس کردن عکس‌های بزرگ (مثل عکس گوشی) پیش از اعمال نویز و Blur

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
image = cv2.imread(str(IMAGE_PATH))
if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

h, w = image.shape[:2]
if max(h, w) > MAX_SIDE:
    scale = MAX_SIDE / max(h, w)
    image = cv2.resize(
        image,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )

rng = np.random.default_rng(42)


def add_gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    noise = rng.normal(loc=0, scale=sigma, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


variants = {
    "clean": image,
    "gaussian_noise_sigma18": add_gaussian_noise(image, sigma=18),
    "gaussian_noise_sigma45": add_gaussian_noise(image, sigma=45),
    "gaussian_blur_11x11": cv2.GaussianBlur(image, (11, 11), 0),
    "gaussian_blur_21x21": cv2.GaussianBlur(image, (21, 21), 0),
    "low_light_45percent": cv2.convertScaleAbs(
        image, alpha=0.45, beta=0
    ),
}

ok, encoded = cv2.imencode(
    ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 25]
)
if not ok:
    raise RuntimeError("JPEG encode failed")
variants["jpeg_quality25"] = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
variants["reduced_contrast_0.65"] = np.clip(
    (image.astype(np.float32) - 127.5) * 0.65 + 127.5,
    0,
    255
).astype(np.uint8)

model = YOLO(MODEL_PATH)
rows = []
summary = []

for name, frame in variants.items():
    cv2.imwrite(str(OUTPUT_DIR / f"{name}.png"), frame)
    result = model.predict(
        source=frame,
        conf=CONF_THRESHOLD,
        verbose=False
    )[0]

    cv2.imwrite(str(OUTPUT_DIR / f"{name}_prediction.png"), result.plot())

    if len(result.boxes) == 0:
        rows.append({
            "variant": name, "class": "(none)",
            "confidence": "", "x1": "", "y1": "", "x2": "", "y2": ""
        })
        summary.append((name, 0, "(none)"))
        continue

    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        score = float(box.conf.item())
        label = result.names[class_id]
        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
        detections.append(f"{label} ({score:.2f})")
        rows.append({
            "variant": name,
            "class": label,
            "confidence": round(score, 4),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
        })
    summary.append((name, len(result.boxes), ", ".join(detections)))

with (OUTPUT_DIR / "predictions.csv").open(
    "w", newline="", encoding="utf-8"
) as file:
    writer = csv.DictWriter(file, fieldnames=[
        "variant", "class", "confidence", "x1", "y1", "x2", "y2"
    ])
    writer.writeheader()
    writer.writerows(rows)

print(f"\nInput size used: {image.shape[1]}x{image.shape[0]} | conf>={CONF_THRESHOLD}")
print(f"{'Variant':<26} | {'Count':>5} | Detections")
print("-" * 72)
for name, count, dets in summary:
    print(f"{name:<26} | {count:>5} | {dets}")
print("\nSaved outputs to", OUTPUT_DIR)
~~~

### چه چیزی تحویل بدهیم؟
<div dir="rtl" align="left">


| توضیح | FP/FN دیده‌شده | Confidence درست | آیا Object درست پیدا شد؟ | وضعیت |
|:---:|:---:|:---:|:---:|:---:|
| ... | ... | ... | ... | ‏Clean |
| ... | ... | ... | ... | ‏Noise با σ=18 |
| ... | ... | ... | ... | ‏Noise با σ=45 |
| ... | ... | ... | ... | ‏Gaussian Blur 11×11 |
| ... | ... | ... | ... | ‏Gaussian Blur 21×21 |
| ... | ... | ... | ... | ‏Low Light |
| ... | ... | ... | ... | ‏JPEG Q=25 |
| ... | ... | ... | ... | ‏Reduced Contrast |
</div>

<p align="center">
  <img src="./images/15-yolo-corruption-results-A.png" width="33%" />
  <img src="./images/15-yolo-corruption-results-B.png" width="33%" />
  <img src="./images/15-yolo-corruption-results-C.png" width="33%" />
  <img src="./images/15-yolo-corruption-results-D.png" width="33%" />
  <img src="./images/15-yolo-corruption-results-E.png" width="33%" />
  <img src="./images/15-yolo-corruption-results-F.png" width="33%" />

  <br />
  نمونهٔ مقایسهٔ خروجی واقعی YOLO روی ۶ حالت (تصویر اصلی و پنج دستهٔ تغییر‌یافته شامل Gaussian Noise، Gaussian Blur، Low Light، JPEG Compression و Reduced Contrast)؛ در کد بالا برای Noise و Blur دو سطح شدت مختلف اجرا می‌شود (جمعاً ۸ حالت). تمام Predictionها با مدل و آستانهٔ Confidence یکسان اجرا شده‌اند تا اثر تغییر شرایط تصویری قابل مقایسه باشد.
  <br />
  <a href="https://docs.ultralytics.com/modes/predict/">Ultralytics — Model Prediction and Results Visualization</a> |
  <a href="https://arxiv.org/abs/1903.12261">Hendrycks & Dietterich — ImageNet-C (2019)</a>
</p>

> **هشدار ارزیابی:** این کد **mAP یا Robust Accuracy محاسبه نمی‌کند**؛ فقط Prediction را ثبت می‌کند. برای نتیجهٔ علمی باید روی مجموعهٔ دارای Annotation، خروجی را با GT بر اساس IoU و پروتکل Match مشخص مقایسه کنید. از یک عکس یا مجموع Confidenceها نمی‌شود mAP نتیجه گرفت.

### آزمون تکمیلی

- آزمایش را روی حداقل **۳۰ تصویر متفاوت** از گروه‌های کوچک/بزرگ، پرنور/کم‌نور و پس‌زمینه‌های گوناگون تکرار کنید؛ این تعداد یک **پیشنهاد کلاسی** است، نه کف آماری معتبر برای نتیجهٔ مقاله‌ای.
- شدت Blur و Noise (و سایر Corruptionها) را در طیف گسترده‌تری، بیش از دو سطحِ پیش‌فرض کد، تغییر دهید تا روند افت عملکرد مشخص‌تر شود.
- ‏Seed، مدل، نسخهٔ Ultralytics، Threshold، اندازهٔ ورودی، دستگاه و نتایجِ همهٔ نمونه‌ها (نه فقط خطاهای جذاب) را ثبت کنید.
- اگر تصاویر از یک ویدیو می‌آیند، Split مستقل در سطح ویدیو یا صحنه رعایت شود.

---

<a id="s14"></a>
# ۱۴. آزمایشگاه B — ساخت Adversarial Example با FGSM

حالا یک مثال **واقعی و قابل‌اجرا** می‌سازیم؛ نه دو عکس ساختگی با برچسب دلخواه. کد از یک ResNet-18 عمومیِ Pretrained استفاده می‌کند و برای آزمایش آموزشی روی تصویری که مجاز به استفاده از آن هستیم طراحی شده است.

## ۱۴.۱. نصب و ورودی

~~~bash
python -m pip install torch torchvision pillow
~~~

اگر GPU دارید، دستور نصب متناسب با Driver و پلتفرم را از [راهنمای رسمی PyTorch](https://pytorch.org/get-started/locally/) بگیرید. یک عکس `test.jpg` در همان پوشه بگذارید. اولین اجرای مدل ممکن است وزن‌ها را دانلود کند.

## ۱۴.۲. کد کامل: FGSM در فضای Pixel

این نسخه عمداً **Normalization را داخل Forward** انجام می‌دهد تا ε دقیقاً به تغییر پیکسل‌های `[0,1]` مربوط باشد؛ همچنین کنار FGSM یک **آزمون کنترلِ نویز تصادفی** با دقیقاً همان اندازهٔ `±ε` در هر پیکسل اجرا می‌کند تا تفاوت جهت تصادفی با جهت Gradient مستقیماً دیده شود. برای سادگی، برچسب پیش‌بینی‌شدهٔ Clean نقش برچسب آزمایشی را دارد؛ **فقط اگر همان پیش‌بینی درست باشد**، تغییر خروجی را می‌توان یک شکستِ طبقه‌بندیِ صحیح در این دمو دانست.

~~~python
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.utils import save_image
from PIL import Image

torch.manual_seed(42)
device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
image_path = Path(sys.argv[1] if len(sys.argv) > 1 else "test.jpg")
if not image_path.is_file():
    raise FileNotFoundError(image_path)

weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights).to(device).eval()
categories = weights.meta["categories"]

# ورودی در بازهٔ [0,1] می‌ماند.
to_tensor = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
)

x = to_tensor(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
x.requires_grad_(True)

logits = model(normalize(x))
clean_label = int(logits.argmax(dim=1).item())
clean_prob = float(logits.softmax(dim=1)[0, clean_label].item())

# صرفاً برچسب اولیهٔ مدل را هدف افزایش Loss قرار می‌دهیم.
loss = F.cross_entropy(logits, torch.tensor([clean_label], device=device))
gradient = torch.autograd.grad(loss, x)[0]

epsilon = 8 / 255
x_adv = (x.detach() + epsilon * gradient.sign()).clamp(0, 1)

# آزمون کنترل: تغییر تصادفی ±epsilon در هر پیکسل با همان بودجهٔ L∞ ولی بدون جهت Gradient
random_sign = torch.randint(0, 2, x.shape, device=device).to(x.dtype) * 2 - 1
x_rand = (x.detach() + epsilon * random_sign).clamp(0, 1)

with torch.no_grad():
    rand_logits = model(normalize(x_rand))
    rand_label = int(rand_logits.argmax(dim=1).item())
    rand_prob = float(rand_logits.softmax(dim=1)[0, rand_label].item())

    adv_logits = model(normalize(x_adv))
    adv_label = int(adv_logits.argmax(dim=1).item())
    adv_prob = float(adv_logits.softmax(dim=1)[0, adv_label].item())

out = Path("extra_results/fgsm")
out.mkdir(parents=True, exist_ok=True)
save_image(x.detach().cpu(), out / "original_preprocessed.png")
save_image(x_rand.cpu(), out / "random_noise_control.png")
save_image(x_adv.cpu(), out / "adversarial.png")

# فقط نمایش تقویت‌شدهٔ قدر مطلق اختلاف؛ تصویر واقعیِ داده‌شده به مدل نیست.
delta = (x_adv - x.detach()).abs()
delta_visual = delta / delta.max().clamp(min=1e-12)
save_image(delta_visual.cpu(), out / "noise_magnitude_enhanced.png")

rand_linf = float((x_rand - x.detach()).abs().max().item())
actual_linf = float((x_adv - x.detach()).abs().max().item())

print(f"Device: {device}")
print(f"Clean:  {categories[clean_label]} | score={clean_prob:.4f}")
print(f"Random: {categories[rand_label]} | score={rand_prob:.4f}")
print(f"Adv:    {categories[adv_label]} | score={adv_prob:.4f}")
print(f"Changed class? Random={clean_label != rand_label} | Adv={clean_label != adv_label}")
print(f"Linf(rand)={rand_linf:.6f}; Linf(adv)={actual_linf:.6f}; epsilon={epsilon:.6f}")
print(f"Outputs: {out}")
~~~

اجرا:

~~~bash
python extra_fgsm.py test.jpg
~~~

> فایل Python را با نام `extra_fgsm.py` ذخیره کنید. کد به‌صورت مفهومی مطابق [مقالهٔ FGSM][R5] و [آموزش رسمی PyTorch][R6] است. **نتیجهٔ دقیق تابع عکس و مدل است**؛ اگر کلاس عوض نشد، این یک نتیجهٔ معتبر برای همان تنظیمات است، نه خطای کد به‌تنهایی.

## ۱۴.۳. تمرین «سگ به گربه» به‌صورت هدف‌دار

در ImageNet، «سگ» و «گربه» یک برچسب واحد ندارند؛ زیرکلاس‌های متعددی وجود دارد. بنابراین برای نمونه، می‌توان کلاس خاص `tabby` را هدف گذاشت. این قطعه را **پس از بخش قبلی در همان فایل** قرار دهید؛ تصویر اولیه بهتر است واقعاً از یک سگ باشد و ابتدا درست طبقه‌بندی شده باشد:

~~~python
# Targeted PGD extension — runs after the previous code
target_id = categories.index("tabby")
target = torch.tensor([target_id], device=device)
x0 = x.detach()
eps_target = 16 / 255
step = 2 / 255
use_random_start = True  # اگر False باشد، حمله بدون شروع تصادفی (I-FGSM / BIM) اجرا می‌شود.

if use_random_start:
    # شروع تصادفی در کرهٔ مجاز L∞ (مطابق PGD در بخش ۶.۲)
    delta_init = torch.empty_like(x0).uniform_(-eps_target, eps_target)
    candidate = (x0 + delta_init).clamp(0, 1)
else:
    candidate = x0.clone()

for step_idx in range(40):
    candidate.requires_grad_(True)
    step_logits = model(normalize(candidate))
    target_loss = F.cross_entropy(step_logits, target)
    grad = torch.autograd.grad(target_loss, candidate)[0]

    if step_idx in (0, 10, 20, 30):
        step_target_prob = float(step_logits.softmax(dim=1)[0, target_id].item())
        print(
            f"PGD step {step_idx:2d}/40 | loss={target_loss.item():.4f}"
            f" | target_score={step_target_prob:.4f}"
        )

    # منفی: کم‌کردن Loss کلاسِ هدف
    candidate = candidate.detach() - step * grad.sign()
    candidate = torch.max(
        torch.min(candidate, x0 + eps_target), x0 - eps_target
    ).clamp(0, 1)

with torch.no_grad():
    pgd_logits = model(normalize(candidate))
    pgd_loss = F.cross_entropy(pgd_logits, target)
    pgd_probs = pgd_logits.softmax(dim=1)[0]
    target_pred = int(pgd_logits.argmax(dim=1).item())
    pred_prob = float(pgd_probs[target_pred].item())
    target_prob = float(pgd_probs[target_id].item())

pgd_linf = float((candidate - x0).abs().max().item())
save_image(candidate.cpu(), out / "targeted_pgd.png")
print(
    f"PGD step 40/40 | loss={pgd_loss.item():.4f}"
    f" | target_score={target_prob:.4f}"
)
print(f"Target class: {categories[target_id]} | target_score={target_prob:.4f}")
print(f"Actual class: {categories[target_pred]} | score={pred_prob:.4f}")
print(f"Targeted success: {target_pred == target_id} | Linf={pgd_linf:.6f}")
~~~

**قید مهم:** این دمو «سگ به گربه» را *امتحان* می‌کند؛ تغییر موفقیت‌آمیز را تضمین نمی‌کند. تغییر دادن ε، تعداد Step یا مدل باید همراه با **مقدار واقعی تغییر و معیار موفقیت** گزارش شود. هیچ نتیجهٔ موفقی را بدون اجرای آزمایش به نام مدل ننویسید.

## ۱۴.۴. جدول ثبت علمی

<div dir="rtl" align="right">

| موفق؟ | کلاس خروجی | کلاس Clean | ε | روش | مدل/وزن | عکس و Ground Truth |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ... | ... | ... | ‏8/255 | ‏Random Noise (کنترل) | ‏ResNet18 / ... | تصویر ۱ |
| ... | ... | ... | ‏8/255 | ‏FGSM | ‏ResNet18 / ... | تصویر ۱ |
| ... | ... | ... | ‏16/255 | ‏Targeted PGD | ‏ResNet18 / ... | تصویر ۱ |
</div>


<p align="center">
  <img src="./images/16-fgsm-pgd-lab-A.png" width="48%" />
  <img src="./images/16-fgsm-pgd-lab-B.png" width="48%" />
  <img src="./images/16-fgsm-pgd-lab-C.png" width="48%" />
  <img src="./images/16-fgsm-pgd-lab-D.png" width="48%" />

  <br />
  مقایسهٔ چهار مرحله از آزمایش خصمانه روی ResNet-18: تصویر اصلی، اندازهٔ Perturbation با نمایش نرمال‌شده، خروجی FGSM با ε=8/255 و خروجی Targeted PGD با هدف کلاس Tabby، ε=16/255 و ۴۰ مرحلهٔ بهینه‌سازی. تغییر کلاس و موفقیت حمله باید بر اساس خروجی واقعی مدل ثبت شوند.
  <br />
  <a href="https://arxiv.org/abs/1412.6572">Goodfellow et al. — FGSM (2015)</a> |
  <a href="https://arxiv.org/abs/1706.06083">Madry et al. — PGD (ICLR 2018)</a>
</p>

### چطور نتیجه را درست تفسیر کنیم؟

- **‏Clean Accuracy** باید قبل از محاسبهٔ نرخ حمله ثبت شود.
- **‏Attack Success Rate** برای حملهٔ Untargeted در ارزیابیِ معمول روی نمونه‌هایی تعریف می‌شود که مدل ابتدا آن‌ها را **درست** زده است:

$$
\mathrm{ASR}_{\text{untargeted}} =
\frac{
\text{correctly classified clean images now misclassified}
}{
\text{correctly classified clean images attacked}
}
$$

- برای Targeted Attack، صورت کسر تعداد ورودی‌هایی است که بعد از حمله **به کلاس هدف موردنظر** رسیده‌اند؛ مخرج و معیار انتخاب نمونه‌ها باید صریح گزارش شود.
- اگر مدل Clean از ابتدا خطا داشته، «خراب شدن بعد از حمله» را به همان شکلِ بالا نمره ندهید.
- در صورت امکان، `Success vs ε` و `Clean vs Robust Accuracy` را روی مجموعهٔ مستقل رسم کنید.

---

<a id="s15"></a>
# ۱۵. آزمایشگاه C — تشخیص Shortcut با تغییر فقط یک عامل

این آزمایش، برخلاف FGSM، Gradient یا دسترسی به Weight نمی‌خواهد. می‌توان آن را با YOLO پروژهٔ قبلی اجرا کرد.

### طرح آزمایش

۱. **یک شیء ثابت** انتخاب کنید: مثلاً بطری، ابزار پزشکی، پیچ، بادکنک یا ماژیک.  
۲. از آن در سه پس‌زمینهٔ متفاوت عکس بگیرید؛ فاصله و نور را تا حد ممکن ثابت نگه دارید.  
۳. همان کار را با **یک شیء متفاوت** انجام دهید تا اثر پس‌زمینه با اثر کلاس قاطی نشود.  
۴. در هر حالت، Prediction را ذخیره کنید و بررسی کنید آیا فقط عوض‌شدن زمینه موجب تغییر Class یا Confidence شده است.  
۵. چند نمونهٔ مستقل داشته باشید. هم مواردی که مدل درست ماند و هم موارد شکست را گزارش کنید.

### ماتریس پیشنهادی

<div dir="rtl" align="center">

| ‏Background C | ‏Background B | ‏Background A | ‏Object |
|:---:|:---:|:---:|:---:|
| عکس ۳ | عکس ۲ | عکس ۱ | شیء کلاس ۱ |
| عکس ۶ | عکس ۵ | عکس ۴ | شیء کلاس ۲ |
</div>


**متغیر مستقل:** Background.  
**متغیر وابسته:** Class/Detection/Confidence و در صورت وجود Label، FP/FN یا IoU.  
**عوامل مزاحم:** نور، اندازهٔ شیء، زاویه، Occlusion، اختلاف Texture و تغییر دوربین.

> اگر خودتان Background را با AI عوض کنید، ممکن است مدلِ تولید تصویر شکل و جزئیات شیء را هم تغییر دهد. برای نتیجهٔ علمی، عکس کنترل‌شده یا ویرایشِ مستند با Mask ثابت مناسب‌تر است.

**نسخهٔ پیشرفته:** از روی ۵۰–۱۰۰ نمونهٔ برچسب‌خورده، Accuracy/mAP را جدا برای هر Background یا دوربین محاسبه کنید؛ عدد نمونه یک پیشنهاد اجرایی است و برای ادعای پژوهشی به تحلیل عدم‌قطعیت بیشتری نیاز دارید.

### یک تستِ مخصوص «توهم»

یک عکس با ۳ شیء واضح تهیه کنید. Ground Truth دستی بنویسید. از VLM بپرسید «چه چیزهایی هست؟» و سپس پرسش بله/خیر دربارهٔ ۳ شیء موجود و ۳ شیء ناموجود مطرح کنید. کلماتِ پرسش را عوض کنید و تکرار کنید. خروجی‌ها را **همراه نام مدل، نسخه، تاریخ، تنظیمات و Prompt** ثبت کنید. معیار سادهٔ کلاسی:

$$
\text{False Object Mention Rate} =
\frac{\text{تعداد اشاره‌های نامعتبر به اشیا}}
{\text{کل اشاره‌های ثبت‌شده به اشیا}}
$$

این معیار سادهٔ کلاسی را با تعریف رسمی `CHAIR` یکی ندانید. برای سنجش پژوهشی از تعریف و Annotation پروتکل اصلی [R13] یا [R14] استفاده کنید.

---

<a id="s16"></a>
# ۱۶. برای اعتماد به یک مدل چه کار کنیم؟ از Test Split تا تصمیم ایمن

در جلسهٔ دوم mAP و Data Leakage را شناختیم. اینجا یک «آزمون اعتماد» اضافه می‌کنیم. توصیهٔ اصلی این است که فرضیهٔ شکست ← آزمون کنترل‌شده ← تحلیل خطا ← اصلاح ← ارزیابی دوباره را اجرا کنیم.
## ۱۶.۱. پنج محور ارزیابی

<div dir="rtl" align="center">

| شواهد پیشنهادی | پرسش | محور |
|:---:|:---:|:---:|
| ‏Per-class Precision/Recall/mAP با GT | مدل روی دادهٔ هم‌توزیع چقدر خوب است؟ | عملکرد عادی |
| منحنی Metric برحسب Severity | نور، نویز، فشرده‌سازی و Blur چه اثری دارند؟ | مقاومت به Corruption |
| آزمون زوجی و External Test | با تغییر Background/دوربین چه می‌شود؟ | مقاوم‌بودن به Shortcut |
| ‏Robust Accuracy و ASR مشروط | در محدودهٔ ε تعیین‌شده چه نرخ شکستی دارد؟ | مقاومت خصمانه |
| ‏Reliability Diagram، OOD، نرخ ارجاع به انسان | در مورد ورودی ناشناخته/مبهم چه می‌کند؟ | رفتار عدم‌قطعیت |
</div>


### حتماً در گزارش بنویسید

- نام و نسخهٔ مدل، وزن، Preprocessing، Postprocessing و Threshold؛
- تعریف دقیق Train/Val/Test و واحد Split (تصویر، بیمار، ویدیو، محل، دستگاه)؛
- نسخهٔ Dataset، Class Mapping، Ground Truth و License؛
- تعداد نمونه و تعداد شکست **در هر زیرگروه**؛
- معیارها و IoU Threshold؛
- اندازهٔ واقعی Perturbation، نوع Norm، تعداد Step/Seed؛
- مثال‌های موفق و ناموفق؛
- محدودیت و دامنهٔ تعمیم نتیجه.

## ۱۶.۲. راهکارها؛ نه «داروی جادویی»

**۱. ‏Data Collection و Split درست:** برای کلاس‌های مختلف، پس‌زمینه، نور، دوربین، محل و شرایط واقعی را متنوع جمع کنید. دادهٔ یک بیمار/ویدیو/Session را بی‌دلیل بین Train و Test تقسیم نکنید. **دادهٔ Test نهایی برای Train استفاده نمی‌شود.**

**۲. ‏Data Audit و Counterfactual Test:** Watermark، Marker، پس‌زمینه، Metadata، Duplicate و تفاوت منبع کلاس‌ها را پیدا کنید. حذف یک Shortcut لزوماً به معنی حذف همهٔ Shortcutهای دیگر نیست. [R3][R4]

**۳. ‏Augmentation هدفمند:** Blur/Noise/Exposure را به اندازهٔ دامنهٔ واقعی اضافه کنید. اگر رنگ جزو تعریف Class است، تغییر شدید Hue ممکن است Label را خراب کند.

**۴. ‏Adversarial Training:** افزودن نمونه‌های خصمانه در Training، در Threat Model تعریف‌شده می‌تواند Robustness را بهتر کند، اما هزینهٔ محاسباتی و Trade-off با Accuracy و تعمیم دارد. هیچ دفاعی را بدون تست حملهٔ قوی مستقل ایمن ننامید. [R5][R7]

**۵. ‏Calibration، تشخیص ناشناخته و Abstention:** آستانهٔ مناسب، برچسب «نامطمئن»، بررسی انسانی و پایش Drift را برای تصمیم‌های پرریسک در نظر بگیرید. Temperature Scaling در شرایط مناسب به Calibration کمک می‌کند؛ به‌تنهایی Shortcut یا حمله را حذف نمی‌کند. [R19]

**۶. ‏Error Analysis روی زیرگروه‌ها:** میانگین mAP ممکن است خطای خطرناک روی یک کلاس کوچک، نور شب یا دوربین خاص را پنهان کند.

**۷. ‏Safety Engineering:** در کاربردهایی مثل هشدار عبور از خط مترو، اگر یک Sensor ساده و مستقل قابل اتکاتر است، همان گزینه را جدی بگیرید؛ و برای سیستم بینایی، Fail-safe، Monitoring، تأخیر و Human Oversight طراحی کنید.

## ۱۶.۳. پل مستقیم به XR و رباتیک

در یک سیستم Mixed Reality، خطای Detection ممکن است به **Overlay اشتباه، جابه‌جایی شیء مجازی یا Interaction نامناسب** منجر شود. بنابراین فقط کلاس شیء مهم نیست؛ باید عمق، Pose، Calibration، Tracking، پایداری در چند فریم و هماهنگی زمان‌بندی هم بررسی شوند.

**سناریوی پیشنهادی کلاس:** یک دستکش واقعی را در محیط آموزشی XR تشخیص می‌دهیم. اگر پس‌زمینه یا نور عوض شود و Detector دستکش را از دست بدهد، آیا سیستم باید همچنان مجوز عبور به مرحلهٔ بعد بدهد؟ پاسخ مهندسی باید شامل تعریف خطر، معیار عملکرد و رفتار ایمن هنگام عدم اطمینان باشد.

---

<a id="s17"></a>
# ۱۷. مینی‌پروژه‌ها، سؤال‌های کلاس و واژه‌نامه

## ۱۷.۱. پیشنهاد پروژه‌های گروهی

### پروژهٔ ۱ — «مدل من رنگ میز را یاد گرفته یا خود ابزار را؟» ⭐

**سطح:** مبتدی، بدون Gradient.  
**کار:** دو شیء را روی سه پس‌زمینهٔ کنترل‌شده قرار دهید؛ با YOLO یا Classifier خودتان آزمایش کنید.  
**تحویل:** جدول شش‌حالته، نمونهٔ درست و غلط، توضیح اینکه چرا این تغییر یک تست Shortcut است.  
**امتیاز اضافه:** یک دادهٔ Test خارجیِ واقعی اضافه کنید.

### پروژهٔ ۲ — «یک ساعت با FGSM»

**سطح:** متوسط؛ PyTorch لازم دارد.  
**کار:** روی ۱۰–۳۰ عکس برچسب‌خوردهٔ مجاز، εهای `0`، `2/255`، `4/255`، `8/255` و `16/255` را اجرا کنید.  
**تحویل:** منحنی Clean/Robust Accuracy، دو نمونهٔ موفق و دو نمونهٔ ناموفق و بحث محدودیت.  
**یادآوری:** نمونه‌های قبلاً اشتباه را در مخرج ASR مشروط وارد نکنید.

### پروژهٔ ۳ — «YOLO در شب و باران»

**سطح:** متوسط.  
**کار:** دیتاست کوچکِ دارای Label را با چند Corruption مستند تغییر دهید.  
**تحویل:** Per-class Recall و mAP در هر سطح شدت، نه فقط Screenshotهای خوشگل.  
**امتیاز اضافه:** اثر `imgsz` و Threshold را جداگانه بررسی کنید.

### پروژهٔ ۴ — «دروغ‌های خیلی مودبانهٔ یک VLM»

**سطح:** بدون GPU؛ اگر دسترسی به مدل تصویر-متن دارید.  
**کار:** تصاویر دارای شمارش و رابطه‌های مکانی مشخص را با سؤال‌های خنثی و القاکننده مقایسه کنید.  
**تحویل:** فهرست ادعاهای قابل‌بررسی، پاسخ‌های واقعی، موارد مثبت/منفی و محدودیت ارزیابی.  
**احتیاط:** نام مدل، نسخه و Prompt را ثبت کنید؛ از روی پنج مثال دربارهٔ همهٔ مدل‌ها حکم ندهید.

## ۱۷.۲. هشت سؤال برای بحث در کلاس

1. چرا یک مدل با mAP بالا ممکن است روی دوربین دیگری شکست بخورد؟
2. آیا همهٔ تصویرهای فریبنده نیازمند حملهٔ عمدی هستند؟
3. اگر Shape Bias یک مدل بیشتر شد، آیا لزوماً Accuracy آن هم بیشتر می‌شود؟
4. چرا Gaussian Noise و FGSM را نباید یک آزمایش دانست؟
5. اگر FGSM خروجی «سگ» را به «ماشین» تبدیل کرد، آیا حملهٔ هدف‌دار «سگ به گربه» موفق شده؟
6. آیا یک نقشهٔ Grad-CAM زیبا برای اثبات درستی مدل کافی است؟
7. چرا «لیوان سفید روی میز» با «میز سفید زیر لیوان» برای VLM الزاماً معادل نیست؟
8. در کاربرد ایمنیِ XR، وقتی مدل نامطمئن است، سیستم چه رفتاری باید داشته باشد؟

<details>
<summary>پیشنهاد پاسخ‌های کوتاه — پس از بحث باز کنید</summary>

1. ‏Shift، Shortcut، تفاوت سنسور و پوشش ناقص Train/Test.
2. نه؛ ImageNet-A نمونهٔ انتخاب‌شدهٔ طبیعی را بررسی می‌کند.
3. خیر؛ Accuracy و Shape Bias معیارهای متفاوت‌اند و Trade-off دارند.
4. ‏FGSM جهت تغییر را با Gradient وابسته به مدل می‌سازد؛ Gaussian Noise تصادفی است.
5. خیر؛ فقط یک خطای غیرهدف‌دار رخ داده است.
6. خیر؛ تست حساسیت مدل، Occlusion، کنترل تصادفی و نمونه‌های متعدد لازم‌اند.
7. ترتیب واژه‌ها و روابط مکانی معنی صحنه را عوض می‌کند؛ Winoground این توانایی را می‌سنجد.
8. بسته به تحلیل خطر: مکث، بررسی مجدد در چند Frame، ارجاع به انسان یا Sensor مستقل.

</details>

## ۱۷.۳. واژه‌نامهٔ تکمیلی
<div dir="rtl" align="left">


| معنی کوتاه | اصطلاح |
|:---:|:---:|
| حفظ عملکرد در شرایط تغییر‌یافتهٔ مشخص | ‏Robustness |
| کارکرد روی داده‌های دیده‌نشده | ‏Generalization |
| تفاوت توزیع دادهٔ استفاده با آموزش | ‏Distribution Shift |
| ورودی خارج از توزیع/دامنهٔ مورد انتظار | ‏Out-of-Distribution (OOD) |
| خراب‌شدن یا تغییر رایج تصویر مثل Noise و Blur | ‏Corruption |
| تعارض دو نشانه مثل Shape و Texture | ‏Cue-Conflict |
| تمایل مدل به سرنخ‌های بافتی | ‏Texture Bias |
| تمایل مدل به سرنخ‌های شکلی در پروتکل مشخص | ‏Shape Bias |
| یادگیری قاعدهٔ ظاهراً مؤثر اما ناپایدار | ‏Shortcut Learning |
| همبستگی غیرقابل‌اتکا برای هدف واقعی | ‏Spurious Correlation |
| تغییر کنترل‌شدهٔ یک عامل و بررسی پاسخ | ‏Counterfactual Test |
| ورودی عمداً طراحی/انتخاب‌شده برای خطا | ‏Adversarial Example |
| تغییر اعمال‌شده بر ورودی | ‏Perturbation |
| شرح توان مهاجم و محدودیت حمله | ‏Threat Model |
| حمله با دسترسی داخلی به مدل | ‏White-box Attack |
| حمله با دسترسی محدود به خروجی | ‏Black-box Attack |
| سوق دادن پاسخ به یک کلاس هدف خاص | ‏Targeted Attack |
| ایجاد هر خطای مجاز در خروجی | ‏Untargeted Attack |
| حملهٔ یک‌مرحله‌ای مبتنی بر علامت Gradient | ‏FGSM |
| حملهٔ تکراری با Projection به ناحیهٔ مجاز | ‏PGD |
| سقف تغییر در Norm تعریف‌شده | ‏Epsilon / ε |
| بیشینهٔ قدر مطلق تغییر مؤلفه‌های ورودی | ‏L-infinity / L∞ |
| ناحیهٔ موضعیِ طراحی‌شده برای خطای مدل | ‏Adversarial Patch |
| تولید ادعایی بدون پشتوانهٔ ورودی در مدل مولد | ‏Hallucination |
| دو چارچوب پژوهشی برای سنجش Hallucination اشیا | ‏CHAIR / POPE |
| روش نقشهٔ مکانیِ اهمیتِ وابسته به کلاس | ‏Grad-CAM |
| سازگاری Confidenceهای جمعی با فراوانی صحت | ‏Calibration |
| نرخ موفقیت با تعریف دقیقِ هدف و مخرج | ‏Attack Success Rate |
| ‏Accuracy در مجموعه و شرایط حمله/تغییر تعریف‌شده | ‏Robust Accuracy |
| خودداری مدل/سیستم از تصمیم در شرایط نامطمئن | ‏Abstention |

</div>


---

<a id="s18"></a>
# ۱۸. منابع علمی، دیتاست‌ها و کدهای اصلی

برای هر موضوع، به‌جای نقل‌قول از وبلاگ‌های بی‌منبع، **مقالهٔ اصلی** یا مخزن پژوهشگران را گذاشته‌ام. پیشنهاد می‌کنم حداقل Abstract، Figureهای اصلی، محدودیت‌های روش و README کد را بخوانید.

## ۱۸.۱. ‏Shape، Texture و Shortcut

[R1]: https://arxiv.org/abs/1811.12231
[R2]: https://github.com/rgeirhos/texture-vs-shape
[R3]: https://arxiv.org/abs/2004.07780
[R4]: https://www.nature.com/articles/s42256-021-00338-7

- **‏[R1] Geirhos et al. (ICLR 2019)** — [ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness][R1]. مقالهٔ کلیدی این جلسه؛ شکل در برابر بافت، آزمایش انسانی و Stylized-ImageNet.
- **‏[R2] Geirhos et al. — [Official texture-vs-shape repository][R2].** دادهٔ Cue-Conflict، ابزار تحلیل، مدل‌ها، اعداد و هشدارهای مجوز.
- **‏[R3] Geirhos et al. (Nature Machine Intelligence, 2020)** — [Shortcut Learning in Deep Neural Networks][R3]. چارچوب مفهومی برای شناخت راه میان‌بُر در یادگیری.
- **‏[R4] DeGrave, Janizek & Lee (2021)** — [AI for radiographic COVID-19 detection selects shortcuts over signal][R4]. نمونهٔ کاربردی و حساس از Confounding در تصاویر پزشکی.

## ۱۸.۲. ‏Adversarial Example و Robustness

[R5]: https://arxiv.org/abs/1412.6572
[R6]: https://docs.pytorch.org/tutorials/beginner/fgsm_tutorial.html
[R7]: https://arxiv.org/abs/1706.06083
[R8]: https://arxiv.org/abs/1903.12261
[R9]: https://arxiv.org/abs/1712.09665
[R10]: https://arxiv.org/abs/1707.08945
[R11]: https://arxiv.org/abs/1707.07397
[R12]: https://arxiv.org/abs/1907.07174

- **‏[R5] Goodfellow, Shlens & Szegedy (2015)** — [Explaining and Harnessing Adversarial Examples][R5]. ایدهٔ FGSM و بحث Perturbation.
- **‏[R6] PyTorch Official Tutorial** — [Adversarial Example Generation][R6]. نمونهٔ آموزشی کدنویسی FGSM و تفاوت White-box/Black-box.
- **‏[R7] Madry et al. (ICLR 2018)** — [Towards Deep Learning Models Resistant to Adversarial Attacks][R7]. PGD، Threat Model و Robust Optimization.
- **‏[R8] Hendrycks & Dietterich (ICLR 2019)** — [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations][R8]. ImageNet-C و ImageNet-P.
- **‏[R9] Brown et al. (2017/2018)** — [Adversarial Patch][R9]. حملهٔ موضعی و قابل مشاهده.
- **‏[R10] Eykholt et al. (CVPR 2018)** — [Robust Physical-World Attacks on Deep Learning Visual Classification][R10]. مثال تابلو در آزمایش فیزیکی.
- **‏[R11] Athalye et al. (ICML 2018)** — [Synthesizing Robust Adversarial Examples][R11]. حملهٔ مقاوم به Transform و جسم سه‌بعدی.
- **‏[R12] Hendrycks et al. (CVPR 2021)** — [Natural Adversarial Examples][R12]. ImageNet-A و ImageNet-O.

## ۱۸.۳. توهم، زبان-تصویر و توضیح‌پذیری

[R13]: https://arxiv.org/abs/1809.02156
[R14]: https://arxiv.org/abs/2305.10355
[R15]: https://openai.com/index/multimodal-neurons/
[R16]: https://arxiv.org/abs/2204.03162
[R17]: https://arxiv.org/abs/1610.02391
[R18]: https://arxiv.org/abs/1810.03292
[R19]: https://arxiv.org/abs/1706.04599
[R20]: https://arxiv.org/abs/1412.1897

- **‏[R13] Rohrbach et al. (EMNLP 2018)** — [Object Hallucination in Image Captioning][R13]. تعریف و سنجهٔ CHAIR.
- **‏[R14] Li et al. (EMNLP 2023)** — [Evaluating Object Hallucination in Large Vision-Language Models][R14]. POPE و تست وجود/عدم وجود Object.
- **‏[R15] OpenAI Research (2021)** — [Multimodal Neurons in Artificial Neural Networks][R15]. مثال‌های Typographic Attack روی CLIP.
- **‏[R16] Thrush et al. (CVPR 2022)** — [Winoground][R16]. سنجش فهم ترتیب و ترکیب معنایی.
- **‏[R17] Selvaraju et al. (ICCV 2017)** — [Grad-CAM: Visual Explanations from Deep Networks][R17].
- **‏[R18] Adebayo et al. (NeurIPS 2018)** — [Sanity Checks for Saliency Maps][R18]. چرا باید توضیح تصویری را هم آزمایش کرد.
- **‏[R19] Guo et al. (ICML 2017)** — [On Calibration of Modern Neural Networks][R19].
- **‏[R20] Nguyen, Yosinski & Clune (CVPR 2015)** — [Deep Neural Networks are Easily Fooled][R20]. تصاویر غیرقابل‌شناسایی با Confidence بالا.

## ۱۸.۴. ابزارهای بازتولید

- **‏[model-vs-human](https://github.com/bethgelab/model-vs-human)** — ابزار ارزیابی مدل روی مجموعه‌های OOD و Cue-Conflict همراه مقایسهٔ انسان و مدل؛ برای ادامهٔ پژوهش Texture/Shape.
- **‏[Hendrycks robustness repo](https://github.com/hendrycks/robustness)** — کدها و اطلاعات Benchmarkهای ImageNet-C/P.
- **‏[POPE official repository](https://github.com/RUCAIBox/POPE)** — اجرای پروتکل پژوهشی Object Hallucination.
- **‏[PyTorch FGSM tutorial][R6]** — شروع عملی FGSM.
- **‏[Geirhos texture-vs-shape repository][R2]** — برای اعداد اصلی و نمودارهای مقاله.

---

# جمع‌بندی نهایی 🌱

جلسهٔ اول یاد گرفتیم **مدل چگونه از پیکسل به Prediction می‌رسد**. جلسهٔ دوم یاد گرفتیم **چطور داده بسازیم، مدل Train کنیم و خروجی را ارزیابی کنیم**. این جلسه سؤال سخت‌تری پرسید:

> **آیا مدل به دلیل درست، جواب درست داده است؟ و اگر شرایط عوض شود، باز هم قابل اعتماد خواهد بود؟**

حالا می‌دانیم:

1. دیدن تصویر برای ماشین با دیدن انسان یکی نیست و مدل ممکن است سرنخ نامناسب را ترجیح دهد.
2. ‏Shape، Texture و Background می‌توانند در تصمیم مدل با هم تعارض داشته باشند.
3. دادهٔ خوب فقط «زیاد» نیست؛ باید متنوع، مستقل، مستند و نمایندهٔ محیط واقعی باشد.
4. حملهٔ Gradient-based با نویز تصادفی فرق دارد؛ موفقیت آن وابسته به شرایط است.
5. مدل تصویر-متن می‌تواند دربارهٔ تصویر ادعای فاقد شاهد بسازد؛ Caption خوش‌خوان مدرک کافی نیست.
6. ‏Confidence و Heatmap به فهم رفتار کمک می‌کنند، اما به‌تنهایی تأییدکنندهٔ صحت و ایمنی نیستند.
7. برای سیستم واقعی، **آزمون کنترل‌شده، معیار روشن، دادهٔ مستقل، اصلاح و ارزیابی دوباره** ضروری‌اند.

**اگر فقط یک جمله از این جلسه به خاطر سپردید:**  
«به جای آنکه فقط بپرسیم مدل *چه جواب داد*، بپرسیم *چرا چنین جوابی داد و تحت چه تغییری آن را عوض می‌کند*.»

حالا نوبت شماست: عکس بگیرید، آزمایش کنید، کد را تغییر بدهید، نتایج شکست را **هم** منتشر کنید و با Issue یا PR به بهترشدن این هندبوک کمک کنید. ❤️🍀

**علی نجارزادگان — نگار عرفانی**  
درس‌نامهٔ تکمیلی بوتکمپ بینایی ماشین — دانشگاه صنعتی اصفهان
