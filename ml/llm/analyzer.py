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
GROQ_MODEL   = "llama-3.3-70b-versatile"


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


def build_prompt(data: UrbanAnalysisInput) -> str:
    func_dist = (
        "توزيع الوظائف:\n" + "\n".join(
            f"  - {k}: {v} مبنى"
            for k, v in data.function_distribution.items()
        )
        if data.function_distribution
        else "توزيع الوظائف: غير متوفر بعد"
    )

    return f"""أنت خبير تخطيط عمراني تكتب تقريراً رسمياً باللغة العربية الفصحى.

أسلوب الكتابة المطلوب:
- جمل قصيرة ومباشرة (لا تتجاوز سطرين)
- ابدأ بالحكم أولاً ثم الدليل (لا العكس)
- لا تكرر الأرقام التي ذُكرت في قسم آخر
- اكتب كخبير يخاطب صانع قرار، وليس كطالب يشرح نتائج
- لا تستخدم عبارات مثل "تظهر النتائج" أو "تُشير البيانات"

بيانات المنطقة المحللة:

المباني:
  - إجمالي المباني: {data.total_buildings}
  - متوسط مساحة البصمة: {data.avg_footprint_m2 or 'غير محسوب'} م²
  - متوسط الارتفاع: {data.avg_height_m or 'غير محسوب'} م
  - متوسط الطوابق: {data.avg_floors or 'غير محسوب'}

استخدامات الأرض:
  - نسبة المباني: {data.built_percentage or 0}% ({data.built_m2 or 0} م²)
  - نسبة المساحات الخضراء: {data.green_percentage or 0}% ({data.green_m2 or 0} م²)
  - نسبة المساحات المفتوحة: {data.open_percentage or 0}%

مؤشرات الكثافة:
  - نسبة مساحة الطوابق (FAR): {data.far or 'غير محسوب'}
  - إجمالي مساحة الطوابق: {data.total_floor_area_m2 or 0} م²
  - التقدير السكاني: {data.population_estimate or 0} شخص

{func_dist}

أعد الرد بصيغة JSON فقط بدون أي نص خارجه:

أعد الرد بـ JSON فقط:
{{
  "executive_summary": "فقرة افتتاحية من 3 جمل قصيرة تصف طابع المنطقة وأبرز خصائصها",
  "density_analysis": "تحليل الكثافة: هل FAR مرتفع أم مقبول؟ ماذا يعني تقدير السكان للبنية التحتية؟",
  "land_use_analysis": "تحليل التوازن بين المباني والخضرة والمساحات المفتوحة ومقارنتها بالمعايير الدولية (WHO: 9م² خضراء/شخص)",
  "risks_observations": "أبرز 3 مخاطر عمرانية ملموسة مرتبة بالأهمية",
  "recommendations": "3 توصيات عملية قابلة للتنفيذ مرقّمة ومختصرة"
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
                "max_tokens":      2048,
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