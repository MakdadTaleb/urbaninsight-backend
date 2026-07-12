from utils.supabase_client import supabase


async def create_report(image_id: str, pdf_path: str) -> dict:
    try:
        response = supabase.table("reports").insert({
            "image_id": image_id,
            "pdf_path": pdf_path,
            "status": "generating"
        }).execute()
        return response.data[0] if response.data else {}
    except Exception as e:
        print(f" create_report error: {str(e)}")
        return {}


async def get_reports_by_image(image_id: str) -> list:
    try:
        response = supabase.table("reports").select(
            "id, generated_at"
        ).eq("image_id", image_id).order("generated_at", desc=True).execute()
        return response.data if response.data else []
    except Exception as e:
        print(f" get_reports_by_image error: {str(e)}")
        return []


async def get_report_by_id(report_id: str) -> dict:
    try:
        response = supabase.table("reports").select("*").eq(
            "id", report_id
        ).single().execute()
        return response.data if response.data else {}
    except Exception as e:
        print(f" get_report_by_id error: {str(e)}")
        return {}


async def update_report_status(report_id: str, status: str, pdf_path: str = None) -> dict:
    try:
        data = {"status": status}
        if pdf_path:
            data["pdf_path"] = pdf_path
        response = supabase.table("reports").update(data).eq("id", report_id).execute()
        return response.data[0] if response.data else {}
    except Exception as e:
        print(f" update_report_status error: {str(e)}")
        return {}