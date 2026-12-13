
import os
import base64
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
from openai import OpenAI

app = FastAPI(title="AI Trading Assistant")

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/analyze-image")
async def analyze_image(
    image: UploadFile = File(...),
    symbol: str = Form("BTCUSDT"),
    timeframe: str = Form("غير محدد")
):
    allowed = ["image/jpeg", "image/png", "image/webp"]

    if image.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail="يرجى رفع صورة PNG أو JPG أو WEBP"
        )

    image_bytes = await image.read()

    if len(image_bytes) > 8 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="حجم الصورة يجب أن يكون أقل من 8MB"
        )

    encoded = base64.b64encode(
        image_bytes
    ).decode("utf-8")

    mime = image.content_type

    prompt = f"""
أنت مساعد لتحليل الأسواق المالية.

حلل صورة الشارت المرفقة للعملة {symbol}.
الإطار الزمني: {timeframe}.

أريد تحليلاً منظماً باللغة العربية:

1. اتجاه السوق: صاعد أم هابط أم عرضي؟
2. تحليل الشموع الظاهرة.
3. مناطق الدعم والمقاومة الواضحة.
4. هل توجد فرصة تداول واضحة؟
5. القرار المبدئي:
   - انتظر
   - لا تدخل
   - فرصة محتملة بشروط

6. إذا كانت البيانات كافية:
   - منطقة الدخول المحتملة
   - وقف الخسارة المقترح
   - الهدف الأول
   - الهدف الثاني

7. اشرح أسباب القرار.
8. اذكر المخاطر والمعلومات الناقصة.

قواعد مهمة:
- لا تخترع أسعاراً أو مؤشرات غير ظاهرة.
- لا تفترض وجود بيانات سوق مباشرة.
- إذا كانت الصورة غير واضحة أو غير كافية،
  اطلب معلومات إضافية ولا تقترح دخولاً.
- لا تعتبر التحليل ضماناً للربح.
- أعط الأولوية لعدم الدخول عند غياب تأكيد واضح.
"""

    try:
        response = await run_in_threadpool(
            client.responses.create,
            model="gpt-4.1-mini",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": prompt
                        },
                        {
                            "type": "input_image",
                            "image_url": (
                                f"data:{mime};base64,{encoded}"
                            ),
                            "detail": "high"
                        }
                    ]
                }
            ],
            max_output_tokens=1000
        )

        return {
            "success": True,
            "analysis": response.output_text
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail="تعذر تحليل الصورة. تحقق من مفتاح API وإعدادات الخدمة."
        )
        
