"""Make small segmentation-disagreement images for a few configured ROIs."""

from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile

from batch_ss_aec_cmyk_decon_python import ss_aec_cmyk_deconvolve


ROOT = Path(r"Z:\Multiplex_IHC_studies\UCSD_AndyLowey_Lustgarten\OHSU_mIHC_UCSD_Lowey\Batch1\Slides\CTRL\Processed")
PAIRS = [
    (ROOT / "ROI01" / "V_reg_KB_UCSD_PDAC_PDACCTRL88_D30_C15R2_H2B_ROI01.tif",
     ROOT / "ROI01" / "label_V_reg_KB_UCSD_PDAC_PDACCTRL88_D30_C15R2_H2B_ROI01.tif"),
    (ROOT / "ROI02" / "V_reg_KB_UCSD_PDAC_PDACCTRL88_D30_C15R2_H2B_ROI02.tif",
     ROOT / "ROI02" / "label_V_reg_KB_UCSD_PDAC_PDACCTRL88_D30_C15R2_H2B_ROI02.tif"),
]
MAX_IMAGES = 2
SIGNAL_PERCENTILE = 99
SIGNAL_THRESHOLD_FRACTION = 0.2
MAX_PREVIEW_DIMENSION = 1200


def process_pair(nuclear_path, mask_path, timestamp):
    image = tifffile.imread(nuclear_path)
    if image.ndim == 3 and image.shape[-1] in (3, 4):
        signal = ss_aec_cmyk_deconvolve(image[..., :3])
    elif image.ndim == 2:
        signal = image
    else:
        raise ValueError(f"Expected a 2D signal or RGB image: {nuclear_path}, {image.shape}")

    mask = tifffile.imread(mask_path)
    if mask.ndim != 2 or mask.shape != signal.shape:
        raise ValueError(f"Mask and signal must be matching 2D images: {mask_path}, {mask.shape} vs {signal.shape}")
    percentile = float(np.percentile(signal, SIGNAL_PERCENTILE))
    if not np.isfinite(percentile) or percentile <= 0:
        raise ValueError(f"Nuclear signal percentile is not positive: {nuclear_path}, {percentile}")
    threshold = percentile * SIGNAL_THRESHOLD_FRACTION
    signal_pixels = signal > threshold
    mask_pixels = mask > 0
    mask_only = mask_pixels & ~signal_pixels
    signal_only = signal_pixels & ~mask_pixels

    background = np.clip(signal.astype(np.float32) / percentile, 0, 1)
    background = (255 * background).astype(np.uint8)
    overlay = np.repeat(background[..., None], 3, axis=2)
    overlay[mask_only] = (255, 165, 0)
    overlay[signal_only] = (255, 0, 0)
    preview = Image.fromarray(overlay)
    preview.thumbnail((MAX_PREVIEW_DIMENSION, MAX_PREVIEW_DIMENSION), Image.Resampling.BOX)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    canvas = Image.new("RGB", (max(preview.width, 440), preview.height + 76), "white")
    canvas.paste(preview, (0, 76))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((8, 8, 22, 22), fill=(255, 165, 0))
    draw.text((30, 7), "Mask without signal", fill="black", font=font)
    draw.rectangle((8, 30, 22, 44), fill=(255, 0, 0))
    draw.text((30, 29), "Signal without mask", fill="black", font=font)
    draw.text((8, 52), f"Threshold: {SIGNAL_THRESHOLD_FRACTION:g} x p{SIGNAL_PERCENTILE} = {threshold:.6g}", fill="black", font=font)
    output = nuclear_path.parent / f"segmentation_triage_{timestamp}.png"
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    canvas.save(output)
    print(f"{output}\n  nuclear: {nuclear_path}\n  mask: {mask_path}")
    print(f"  p{SIGNAL_PERCENTILE}: {percentile:.3f}, threshold: {threshold:.3f}, "
          f"mask-only: {mask_only.sum()}, signal-only: {signal_only.sum()}")


def main():
    pairs = PAIRS[:MAX_IMAGES]
    if not pairs or any(mask is None for _, mask in pairs):
        raise ValueError("Set the segmentation mask path for each pair in PAIRS before running.")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for nuclear_path, mask_path in pairs:
        process_pair(Path(nuclear_path), Path(mask_path), timestamp)


if __name__ == "__main__":
    main()
