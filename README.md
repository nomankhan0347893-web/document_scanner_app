# Document Scanner

A Streamlit application that turns a photograph of a paper document into a clean, flat, high-contrast scan. It finds the document's four corners, corrects the perspective, and returns an image that reads like it came from a flatbed scanner.

Live demo: https://document-scan-noman.streamlit.app/

## Description

Photographs of documents are rarely usable as they are. The paper sits at an angle, the lighting is uneven, and the background shows through around the edges. This application handles all three in one pass.

The user uploads an image. The app finds the largest rectangular region that looks like paper, warps that region into a straight rectangle, trims the residual border, then separates ink from paper with an adaptive threshold. The result downloads as a PNG.

## How It Works

The pipeline runs in five stages, all in `utils/processing_utils.py`.

Lighting correction converts to the LAB colour space and applies CLAHE to the luminance channel, which evens out shadows without washing out text.

Edge detection converts to grayscale, applies a bilateral filter to suppress noise while keeping edges sharp, runs Canny, then closes small gaps morphologically. Closing matters because printed pages often produce broken edge chains, and a broken chain means no closed contour.

Contour search walks every candidate, rejects anything smaller than two percent of the image, rejects extreme aspect ratios, and scores the rest by area weighted against rectangularity. The best candidate is treated as the document.

Perspective transform orders the four corners, computes output size from the real edge lengths, warps, then trims the leftover border using an Otsu threshold.

Enhancement measures Laplacian variance to decide whether the content is printed or handwritten, then applies a sharpening kernel with adaptive thresholding for print, or a gentler CLAHE with adaptive thresholding for handwriting.

## Results

The application produces clean binary scans from reasonably lit photographs where the whole document is in frame. It works best on white or light paper against a contrasting background.

It fails or degrades in four situations: the document is partly out of frame, the background is a similar colour to the paper, the page is heavily curved or folded, or the light is too dark for edges to be recoverable. In the first case the app reports a failure rather than returning a bad scan.

## Tech Stack

- Streamlit for the interface
- OpenCV for all image processing
- NumPy for array operations
- Pillow for image handling

## Getting Started

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Open http://localhost:8501.

The sidebar has three controls: the maximum resize dimension used during detection, a toggle for the intermediate edge map, and a toggle for showing the original beside the result. Once a scan exists, four sliders allow manual cropping before download.

## Project Structure

```
document_scanner_app/
├── app.py
├── utils/
│   ├── image_utils.py          Loading, grayscale, resizing
│   └── processing_utils.py     The scanning pipeline
├── requirements.txt
└── README.md
```

`processing_utils.py` also runs standalone. Executing it processes every image in its configured input folder and opens the original, edge map, detected contour and final scan in OpenCV windows, which is useful for tuning the thresholds against a fixed set of images.

## Configuration

The main tuning points are the Canny thresholds, currently 50 and 150, and the minimum area fraction in the contour filter, currently 0.02. If the app misses a document that is plainly visible, lower the Canny lower bound and reduce the minimum area fraction. If it locks onto the wrong rectangle, raise the minimum area fraction.

The resize slider affects detection only. The final warp always runs at the original resolution.

## Limitations

The detector assumes one roughly rectangular sheet. Two documents side by side produce one of them. Pages with very low contrast against their background are not detected. There is no automatic rotation correction for upside-down pages.

The printed-versus-handwritten decision is a single threshold on Laplacian variance. It is a heuristic rather than a classifier and will occasionally pick the wrong branch.

## Author

Noman Khan
GitHub: https://github.com/nomankhan0347893-web

## License

Educational project. No license file is included, so the default copyright applies.
