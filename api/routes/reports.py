# from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
# from fastapi.responses import StreamingResponse
# from api.auth import get_current_user
# from api.schemas.report import ReportsListResponse, GenerateReportResponse
# from repositories.reports_repository import (
#     create_report,
#     get_reports_by_image,
#     get_report_by_id
# )
# from api.services.report_gen import generate_pdf
# from utils.storage import get_file_stream

# router = APIRouter(tags=["reports"])


# @router.post("/images/{image_id}/reports", response_model=GenerateReportResponse)
# async def create_new_report(
#     image_id: str,
#     background_tasks: BackgroundTasks,
#     user=Depends(get_current_user)
# ):
#     try:
#         # تأكد إن التحليل خلص
#         from repositories.images_repository import get_image_by_id
#         image = await get_image_by_id(image_id, user.id)

#         if not image:
#             raise HTTPException(status_code=404, detail="Image not found")
#         if image["status"] != "completed":
#             raise HTTPException(status_code=400, detail="Analysis not completed yet")

#         # إنشاء سجل التقرير
#         report = await create_report(image_id, pdf_path="")
#         if not report:
#             raise HTTPException(status_code=500, detail="Failed to create report")

#         # توليد PDF في الخلفية
#         background_tasks.add_task(generate_pdf, report["id"], image_id)

#         return GenerateReportResponse(
#             report_id=report["id"],
#             status="generating"
#         )
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.get("/images/{image_id}/reports", response_model=ReportsListResponse)
# async def list_reports(image_id: str, user=Depends(get_current_user)):
#     try:
#         reports = await get_reports_by_image(image_id)
#         return ReportsListResponse(reports=reports)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.get("/reports/{report_id}/download")
# async def download_report(report_id: str, user=Depends(get_current_user)):
#     try:
#         report = await get_report_by_id(report_id)
#         if not report:
#             raise HTTPException(status_code=404, detail="Report not found")
#         if report.get("status") != "completed":
#             raise HTTPException(status_code=400, detail="Report not ready yet")

#         # جلب الـ PDF من Storage
#         pdf_stream = await get_file_stream(report["pdf_path"])

#         return StreamingResponse(
#             pdf_stream,
#             media_type="application/pdf",
#             headers={
#                 "Content-Disposition": "attachment; filename=urbaninsight_report.pdf"
#             }
#         )
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))


# @router.get("/images/{image_id}/export/dxf")
# async def export_dxf(image_id: str, user=Depends(get_current_user)):
#     try:
#         from repositories.images_repository import get_image_by_id
#         image = await get_image_by_id(image_id, user.id)

#         if not image:
#             raise HTTPException(status_code=404, detail="Image not found")
#         if image["status"] != "completed":
#             raise HTTPException(
#                 status_code=400,
#                 detail={"error": "not_ready", "message": "Analysis must be completed first"}
#             )

#         from api.services.dxf_export import generate_dxf
#         dxf_stream = await generate_dxf(image_id)

#         return StreamingResponse(
#             dxf_stream,
#             media_type="application/dxf",
#             headers={
#                 "Content-Disposition": f"attachment; filename=urbaninsight_{image_id}.dxf"
#             }
#         )
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))