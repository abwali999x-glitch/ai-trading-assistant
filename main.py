import os, base64
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

app = FastAPI(title="AI Trading Assistant")
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")

def client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise HTTPException(503, "لم يتم إعداد مفتاح الذكاء الاصطناعي على الخادم.")
    return OpenAI(api_key=key)

@app.post("/chat")
async def chat(message: str = Form(...)):
    try:
        response = client().responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            input=[{"role":"user","content":[{"type":"input_text","text":
                "أجب بالعربية وبوضوح. أنت مساعد تعليمي عام، لا تقدم ضمانات ربح أو أوامر تداول مؤكدة. "+message
            }]}]
        )
        return {"answer": response.output_text}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, "تعذر الاتصال بخدمة الذكاء الاصطناعي: " + str(e)[:250])

@app.post("/analyze")
async def analyze(image: UploadFile = File(...), question: str = Form("حلل صورة الشارت")):
    if image.content_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(400, "ارفع صورة PNG أو JPG أو WEBP.")
    data = await image.read()
    if len(data) > 12 * 1024 * 1024:
        raise HTTPException(400, "حجم الصورة أكبر من 12 ميجابايت.")
    encoded = base64.b64encode(data).decode("utf-8")
    mime = image.content_type
    prompt = (
        "حلل صورة الشارت لأغراض تعليمية فقط وبالعربية. "
        "اذكر الاتجاه الظاهر، بنية الشموع، مناطق الدعم والمقاومة المحتملة إن أمكن، "
        "وما الذي قد يؤكد أو يبطل السيناريو. اختم بتقييم: صعود محتمل / هبوط محتمل / انتظار. "
        "لا تخترع أسعاراً أو مؤشرات غير ظاهرة، ولا تدّع معرفة المستقبل أو نسبة نجاح مؤكدة. "
        "نبه أن التداول عالي المخاطر. طلب المستخدم: " + question
    )
    try:
        response = client().responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
            input=[{"role":"user","content":[
                {"type":"input_text","text":prompt},
                {"type":"input_image","image_url":f"data:{mime};base64,{encoded}"}
            ]}]
        )
        return {"answer": response.output_text}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, "فشل التحليل: " + str(e)[:250])
