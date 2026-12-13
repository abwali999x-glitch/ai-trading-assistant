
import os
import base64
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

app = FastAPI(title="AI Trading Assistant")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def home():
    return FileResponse("static/index.html")


@app.post("/analyze")
async def analyze_chart(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image")

    image_bytes = await file.read()

    if len(image_bytes) > 8 * 1024 * 1024:
        raise HTTPException(400, "Image must be under 8 MB")

    image_data = base64.b64encode(image_bytes).decode("utf-8")

    mime = file.content_type

    try:
        response = client.responses.create(
            model="gpt-6-astra",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": """
أنت مساعد لتحليل الرسوم البيانية للعملات الرقمية.

حلل صورة الشارت وحدد:
1. اتجاه السوق.
2. مناطق الدعم والمقاومة الظاهرة.
3. الأنماط والمؤشرات التي يمكن قراءتها.
4. سيناريو الصعود والهبوط.
5. هل توجد فرصة تداول واضحة أم الأفضل الانتظار؟

إذا كانت المعلومات غير واضحة فلا تخمن.

اعرض النتيجة باللغة العربية بهذا الشكل:
الاتجاه:
الدعم:
المقاومة:
فرصة الدخول:
وقف الخسارة:
الأهداف:
القرار: شراء محتمل / بيع محتمل / انتظار

لا تقدم توصية مؤكدة ولا تخترع أسعاراً غير ظاهرة.
"""
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:{mime};base64,{image_data}"
                        }
                    ]
                }
            ]
        )

        return {"analysis": response.output_text}

    except Exception as e:
        raise HTTPException(500, detail=str(e))
    
