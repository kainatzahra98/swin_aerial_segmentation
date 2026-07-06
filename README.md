# Swin Aerial Segmentation

This repository contains a Jupyter Notebook to perform semantic segmentation on aerial images using a Swin Transformer + UPerNet model pre-trained on ADE20K.

## Files Included

- `swin_aerial_segmentation.ipynb`: The main notebook containing the segmentation code, designed to be run on Google Colab for easy GPU access and execution.
- `test_images.py`: A standalone Python script containing the segmentation logic for local testing.
- `aerial_images/`: A directory containing sample aerial images for testing.
- `180.jpg_comparison.png`: A sample result showing the original image alongside the segmentation mask overlay.

## Model Details

The model used is `openmmlab/upernet-swin-base` from Hugging Face Transformers. It utilizes:
- **Backbone**: Swin Transformer (Base)
- **Segmentation Head**: UPerNet
- **Pre-training**: ADE20K dataset

### Limitations on Aerial Imagery
Because the ADE20K dataset is based on ground-level photos rather than aerial/drone shots, the model accurately classifies broad semantic categories (like water and vegetation) but tends to lump various hardscapes (wood decking, stone tiles, gravel) into a generic "pavement" or "floor" class from a top-down perspective. For highly accurate mapping of specific surface materials, the Swin backbone should be fine-tuned on dedicated aerial datasets such as ISPRS Potsdam/Vaihingen, LoveDA, or iSAID.

## Usage (Google Colab)

1. Open `swin_aerial_segmentation.ipynb` in Google Colab.
2. Go to `Runtime` -> `Change runtime type` and select a GPU.
3. Run the cells. You will be prompted to upload your test images.
4. The notebook will process the images and provide a visual comparison with an opacity slider and download links.
