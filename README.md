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

## Experimentation & Findings (Out-of-Domain Testing)

I recently conducted an experiment testing the limits of this general-purpose segmentation model. I cloned the official Swin Transformer + UPerNet model (pre-trained on the ground-level ADE20K dataset) and tested it against something it wasn't trained for: **top-down aerial drone imagery**. 

The results were fascinating and highlighted the challenges of domain shift in Computer Vision:

- ✅ **The Good**: Despite zero training on aerial data, the model perfectly isolated water bodies and accurately detected vegetation/plants from a top-down perspective.
- ❌ **The Limitations**: As expected from a ground-level dataset, it struggled to differentiate between various hardscapes (wood decking vs. stone tiles vs. gravel), classifying them all under a massive "pavement/floor" umbrella. 

### Future Research Direction 🧠
This experiment perfectly highlights the challenge of domain shift in Computer Vision. My next goal and research direction is to fine-tune this Swin backbone on dedicated aerial datasets (like ISPRS Potsdam/Vaihingen, LoveDA, or iSAID) to achieve pixel-perfect mapping for complex terrains and materials.

## Usage (Google Colab)

1. Open `swin_aerial_segmentation.ipynb` in Google Colab.
2. Go to `Runtime` -> `Change runtime type` and select a GPU.
3. Run the cells. You will be prompted to upload your test images.
4. The notebook will process the images and provide a visual comparison with an opacity slider and download links.
