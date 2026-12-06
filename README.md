# Extension — Blind Classical Image Denoising

Design one automatic single-image denoising method using Mean, Median, Gaussian,
or creative classical combinations of these filters. Choose parameters
from image content. Deep-learning methods, pretrained models and BM3D are excluded
under this assignment's rules. The same fixed decision rule must handle every input.

## Development data

`development/clean` contains 24 clean grayscale reference crops.
`development/noisy` contains their 24 corrupted counterparts, D001–D024.
`development/development_manifest.csv` maps input_file to clean_file and records
noise_family, parameters (JSON) and seed. Four families are represented equally:
Gaussian, Salt-and-Pepper, mixed noise and spatially varying Gaussian noise.
Tune your method using Development only. Clean images are used for evaluation.
Each image must be processed independently.

## Setup and execution

Use Python 3.10 or later. Run from this extracted folder:

```bash
python -m pip install -r requirements.txt
python main.py --input-dir development/noisy --output-dir development_outputs
```

Edit `denoise_image` in `main.py` and add helpers as needed. The supplied baseline
chooses 3x3 Median if more than 2% of pixels have intensity <=5 or >=250;
otherwise it uses 3x3 Mean. It is an executable starting point.
Your entry point must accept `--input-dir` and `--output-dir` with arbitrary paths.
Save one grayscale 8-bit PNG per input, preserving its filename and dimensions.
Support both 128x128 and 256x256 images. Process inputs separately without network
access, user interaction, or filename-dependent filter choices.

## Evaluation

The instructor will run your code on 24 hidden Test images. PSNR uses peak=255
and floating-point MSE over the full image. The primary ranking metric is the
equal-weight mean of four family mean PSNRs. The higher worst-family mean PSNR
breaks ties. The numerical conversion to course marks is announced by the instructor.

## How to submit

Submit `HW_2_Lastname_Firstname.zip` containing one top-level `STUDENT_ID` folder. Place
`main.py`, `requirements.txt`, your helper modules, and
`development_results.csv` directly inside that folder. Include the following
columns in the CSV: input_file, method, parameters, noisy_psnr_db, restored_psnr_db.
Include all code and local assets needed for an offline run. List any additional
dependencies and their tested versions. The instructor supplies hidden Test inputs
and generates final outputs after submission.

## Other included files

`tools/metrics.py` evaluates one reference/output pair. For example:

```bash
python tools/metrics.py development/clean/aerial_256_q3.png development_outputs/D001.png
```

`PREVIEW_EXTENSION_DEVELOPMENT.png` is a visual overview, not evaluation input.
`requirements.txt` lists NumPy, Pillow, SciPy, and OpenCV.
