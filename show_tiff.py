# import rasterio
# import matplotlib.pyplot as plt
# import numpy as np

# with rasterio.open("C:/Users/Lenovo/Desktop/RGB-PanSharpen_AOI_2_Vegas_img4.tif") as src:
#     print(f"CRS: {src.crs}")
#     print(f"Size: {src.width}x{src.height}")
#     print(f"Bands: {src.count}")
#     print(f"Dtype: {src.dtypes}")
#     print(f"Nodata: {src.nodata}")

#     img = src.read([1, 2, 3]).transpose(1, 2, 0).astype(np.float32)

#     # نفس منطق pipeline.py بالضبط — استثناء الأصفار من الحساب
#     out = np.zeros_like(img)
#     for i in range(3):
#         band = img[:, :, i]
#         nonzero = band[band > 0]
#         print(f"Band {i}: min={band.min()}, max={band.max()}, nonzero_count={nonzero.size}, total={band.size}")
#         if nonzero.size == 0:
#             continue
#         p2, p98 = np.percentile(nonzero, (2, 98))
#         out[:, :, i] = np.clip((band - p2) / max(p98 - p2, 1e-6) * 255, 0, 255)

#     out = out.astype(np.uint8)

#     plt.figure(figsize=(12, 12))
#     plt.imshow(out)
#     plt.title("TIFF Preview (matching pipeline normalize)")
#     plt.axis("off")
#     plt.show()

# test_yolo.py
# import rasterio
# import numpy as np
# from ml.yolo.runner import run_yolo
# from utils.geo import load_image_array

# IMG_PATH = "C:/Users/Lenovo/Desktop/RGB-PanSharpen_AOI_2_Vegas_img4.tif"

# with rasterio.open(IMG_PATH) as src:
#     print(f"CRS: {src.crs}")
#     print(f"res: {src.res}")          # الـ resolution الخام
#     print(f"dtype: {src.dtypes}")
#     print(f"size: {src.width}x{src.height}")

# with rasterio.open(IMG_PATH) as src:
#     image_bytes = open(IMG_PATH, "rb").read()
#     meta = {
#         "gsd": src.res[0] * 111_320,
#         "crs": str(src.crs),
#         "transform": src.transform,
#         "sun_azimuth": None,
#         "sun_elevation": None,
#         "skip_height_estimation": True,
#     }

# image_raw = load_image_array(image_bytes)
# buildings = run_yolo(image_raw, meta)

# print(f"✅ buildings detected: {len(buildings)}")
# for b in buildings[:3]:
#     print(f"  - conf={b['detection_confidence']} | area={b['footprint_area_m2']}m²")


# شغّل هذا مرة وحدة فقط من terminal
# from transformers import SegformerForSemanticSegmentation
# model = SegformerForSemanticSegmentation.from_pretrained(
#     "nvidia/mit-b2",
#     num_labels=3,
#     ignore_mismatched_sizes=True,
# )
# model.save_pretrained("models/segformer-b2-base")
# print("✅ محفوظ محلياً")