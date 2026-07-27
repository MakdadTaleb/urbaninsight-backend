"""
UrbanInsight — FR-9 LLM Urban Analysis
مسؤولية واحدة: بناء الـ prompt وإرساله لـ Groq API وتحليل الرد.
لا يعرف شيئاً عن DB أو Storage أو HTTP routes.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL   = "mixtral-8x7b-32768"


@dataclass
class UrbanAnalysisInput:
    total_buildings:       int
    avg_footprint_m2:      Optional[float]
    built_percentage:      Optional[float]
    green_percentage:      Optional[float]
    open_percentage:       Optional[float]
    built_m2:              Optional[float]
    green_m2:              Optional[float]
    avg_height_m:          Optional[float]
    avg_floors:            Optional[float]
    far:                   Optional[float]
    total_floor_area_m2:   Optional[float]
    population_estimate:   Optional[int]
    function_distribution: dict = field(default_factory=dict)


@dataclass
class UrbanAnalysisResult:
    executive_summary:   str
    density_analysis:    str
    land_use_analysis:   str
    risks_observations:  str
    recommendations:     str
    raw_response:        str

URBAN_STANDARDS = """
معايير دولية للمقارنة (UN-Habitat / WHO):
- FAR مناطق سكنية منخفضة: 0.3-0.8 | متوسطة: 0.8-2.0 | عالية: 2.0+
- نسبة المساحات الخضراء المثالية: 30%+ | الحد الأدنى WHO: 9م²/شخص
- نسبة البناء القصوى للمناطق السكنية: 60-70%
- متوسط الارتفاع السكني المنخفض: أقل من 10م | متوسط: 10-25م | عالي: 25م+
- كثافة سكانية معقولة: 100-300 شخص/هكتار
"""

EXPERT_ROLE = """
أنت د. [اسم]، خبير تخطيط عمراني بخبرة 20 عاماً، 
استشاري لدى UN-Habitat وعدة بلديات عربية.
تكتب تقريراً رسمياً سيُقدَّم لمجلس بلدي لاتخاذ قرارات تخطيطية.
"""

def build_prompt(data: UrbanAnalysisInput) -> str:
    func_dist = (
        "توزيع الوظائف:\n" + "\n".join(
            f"  - {k}: {v} مبنى"
            for k, v in data.function_distribution.items()
        )
        if data.function_distribution
        else "توزيع الوظائف: غير متوفر بعد"
    )

    return f"""{EXPERT_ROLE}

{URBAN_STANDARDS}

بيانات المنطقة المحللة:
- إجمالي المباني: {data.total_buildings}
- متوسط الارتفاع: {data.avg_height_m}م ({"منخفض" if data.avg_height_m < 10 else "متوسط" if data.avg_height_m < 25 else "عالٍ"})
- متوسط الطوابق: {data.avg_floors}
- نسبة البناء: {data.built_percentage}% ({"مرتفعة" if data.built_percentage > 70 else "معقولة" if data.built_percentage > 50 else "منخفضة"})
- المساحات الخضراء: {data.green_percentage}% ({"حرجة — أقل من الحد الأدنى" if data.green_percentage < 15 else "مقبولة" if data.green_percentage < 30 else "جيدة"})
- FAR: {data.far} ({"منخفض" if data.far < 0.5 else "مقبول" if data.far < 1.5 else "مرتفع"})
- - السكان المقدّرون: {data.population_estimate} شخص إجمالي في المنطقة (وليس كثافة/هكتار)

قواعد الكتابة:
- قارن كل رقم بالمعايير الدولية المذكورة
- حدد بوضوح: هل الوضع جيد / مقبول / مثير للقلق / حرج
- التوصيات يجب أن تكون محددة وقابلة للتنفيذ (لا "زيادة الخضرة" بل "إضافة حديقة عامة بحد أدنى 2000م² لكل 500 مبنى")
- اكتب بأسلوب تقرير رسمي لا مقال أكاديمي

أعد الرد بـ JSON فقط:
{{
  "executive_summary": "3 جمل: طابع المنطقة + أبرز ميزة + أبرز تحدي",
  "density_analysis": "تحليل FAR والكثافة السكانية مقارنةً بالمعايير + حكم واضح",
  "land_use_analysis": "تحليل نسب الاستخدام مقارنةً بمعيار WHO + تأثير على السكان",
  "risks_observations": "اكتب 3 مخاطر كنص مستمر بدون JSON أو قوائم — جملة واحدة لكل خطر مفصولة بنقطة.",
  "recommendations":    "اكتب 3 توصيات كنص مستمر بدون JSON أو قوائم — جملة واحدة لكل توصية مفصولة بنقطة.",
}}"""


async def call_groq_api(prompt: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in environment variables")

    async with httpx.AsyncClient(timeout=60.0) as client:
        response = await client.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
            },
            json={
                "model":    GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature":     0.3,
                "response_format": {"type": "json_object"},
            },
        )
        response.raise_for_status()

    data = response.json()
    logger.info(f"Groq API: tokens={data['usage']['total_tokens']}")
    return data["choices"][0]["message"]["content"]


def parse_llm_response(raw: str) -> UrbanAnalysisResult:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse LLM JSON: {e} | raw={raw[:300]}")
        return UrbanAnalysisResult(
            executive_summary  = "تعذّر تحليل البيانات تلقائياً.",
            density_analysis   = raw,
            land_use_analysis  = "",
            risks_observations = "",
            recommendations    = "",
            raw_response       = raw,
        )

    return UrbanAnalysisResult(
        executive_summary  = parsed.get("executive_summary",  ""),
        density_analysis   = parsed.get("density_analysis",   ""),
        land_use_analysis  = parsed.get("land_use_analysis",  ""),
        risks_observations = parsed.get("risks_observations", ""),
        recommendations    = parsed.get("recommendations",    ""),
        raw_response       = raw,
    )


async def analyze_urban_area(data: UrbanAnalysisInput) -> UrbanAnalysisResult:
    """Entry point — build_prompt → call_groq_api → parse_llm_response"""
    logger.info(f"FR-9: analyzing | buildings={data.total_buildings}")
    prompt = build_prompt(data)
    raw    = await call_groq_api(prompt)
    result = parse_llm_response(raw)
    logger.info(f"FR-9 done: summary='{result.executive_summary[:60]}...'")
    return result