import rasterio
import matplotlib.pyplot as plt
import numpy as np

with rasterio.open("E:/Downloads/RGB-PanSharpen_AOI_3_Paris_img41.tif") as src:
    print(f"CRS: {src.crs}")
    print(f"Size: {src.width}x{src.height}")
    print(f"Bands: {src.count}")
    print(f"Dtype: {src.dtypes}")
    print(f"Nodata: {src.nodata}")

    img = src.read([1, 2, 3]).transpose(1, 2, 0).astype(np.float32)

    # نفس منطق pipeline.py بالضبط — استثناء الأصفار من الحساب
    out = np.zeros_like(img)
    for i in range(3):
        band = img[:, :, i]
        nonzero = band[band > 0]
        print(f"Band {i}: min={band.min()}, max={band.max()}, nonzero_count={nonzero.size}, total={band.size}")
        if nonzero.size == 0:
            continue
        p2, p98 = np.percentile(nonzero, (2, 98))
        out[:, :, i] = np.clip((band - p2) / max(p98 - p2, 1e-6) * 255, 0, 255)

    out = out.astype(np.uint8)

    plt.figure(figsize=(12, 12))
    plt.imshow(out)
    plt.title("TIFF Preview (matching pipeline normalize)")
    plt.axis("off")
    plt.show()