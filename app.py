import io
import os
import cv2
import numpy as np
import pymupdf
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()  # Automatically loads GEMINI_API_KEY from your .env file
st.set_page_config(page_title="Handwriting Analysis & OCR", layout="wide")

# Computer Vision Pre-Processing
def analyze_notebook_ink(pil_image: Image.Image):
    """Detects pen ink contours while ignoring spiral bindings and ruled lines."""
    img = np.array(pil_image.convert("RGB"))
    h_img, w_img, _ = img.shape
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    # Mask out spiral binding on far left and page edge on right
    thresh[:, : int(w_img * 0.08)] = 0
    thresh[:, int(w_img * 0.97) :] = 0

    # Remove horizontal notebook ruled lines
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (60, 1))
    detected_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel, iterations=2)
    clean_ink = cv2.subtract(thresh, detected_lines)

    # Group nearby ink strokes into word/line regions
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 4))
    grouped = cv2.dilate(clean_ink, dilate_kernel, iterations=1)
    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    annotated = img.copy()
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 25 < w < w_img * 0.85 and 10 < h < h_img * 0.15:
            boxes.append((x, y, w, h))
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 190, 0), 2)

    boxes.sort(key=lambda b: b[1])
    return Image.fromarray(annotated), boxes


# Statistical Handwriting Metrics
def compute_metrics(boxes, extracted_text: str):
    words = extracted_text.split()
    lines = [line for line in extracted_text.splitlines() if line.strip()]
    if not boxes:
        return {
            "Transcribed Lines": len(lines),
            "Total Words": len(words),
            "Total Characters": len(extracted_text.replace("\n", "")),
        }

    heights = [b[3] for b in boxes]
    left_margins = [b[0] for b in boxes]
    return {
        "Transcribed Lines": len(lines),
        "Total Words": len(words),
        "Total Characters": len(extracted_text.replace("\n", "")),
        "Avg Stroke Height (px)": round(float(np.mean(heights)), 1),
        "Size Consistency (%)": round(
            max(0.0, 100.0 - (np.std(heights) / (np.mean(heights) + 1e-5)) * 100), 1
        ),
        "Margin Alignment Drift (px)": round(float(np.std(left_margins)), 1),
    }

# Streamlit UI & Sidebar Settings
st.title("Handwriting Analysis & Text Extraction")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input(
        "Gemini API Key",
        value=os.environ.get("GEMINI_API_KEY", ""),
        type="password",
        help="Get a free key from aistudio.google.com/apikey",
    )
    mode = st.selectbox(
        "Extraction Mode",
        [
            "Exact Transcription",
            "Transcription + Clean Study Notes Summary",
        ],
    )

uploaded = st.file_uploader(
    "Upload handwritten image or PDF",
    type=["png", "jpg", "jpeg", "webp", "pdf"],
)

if uploaded:
    pages = []  # Each item: (pil_image, native_pdf_text)
    if uploaded.type == "application/pdf":
        pdf_doc = pymupdf.open(stream=uploaded.read(), filetype="pdf")
        for page in pdf_doc:
            native_text = page.get_text("text").strip()
            pix = page.get_pixmap(dpi=150)
            pil_img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            pages.append((pil_img, native_text))
    else:
        pages.append((Image.open(uploaded).convert("RGB"), ""))

    annotated_img, boxes = analyze_notebook_ink(pages[0][0])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader(f"Detected Text/Ink Regions (Page 1 of {len(pages)})")
        st.image(annotated_img, width="stretch")

    with col2:
        st.subheader("Extracted Text & Analysis")
        if st.button("Extract & Analyze", type="primary"):
            if not api_key:
                st.error("Paste your Gemini API Key in the left sidebar or .env file.")
            else:
                with st.spinner(f"Extracting {len(pages)} page(s)..."):
                    try:
                        client = genai.Client(
                            api_key=api_key,
                            http_options=types.HttpOptions(timeout=15_000),
                        )
                        prompt = (
                            "Extract and transcribe ALL visible text in this image accurately—whether it is "
                            "handwritten, printed, or a mix of both. Preserve line breaks, arrows (->), "
                            "bullet points, and document structure. Ignore ruled notebook lines, margins, "
                            "and background surfaces. Output only the extracted text."
                            if mode == "Exact Transcription"
                            else "First extract and transcribe ALL visible text accurately (both handwritten "
                            "and printed), then provide a clean, structured bullet-point summary of the content."
                        )
                        used_model = "PyMuPDF (native text)"
                        all_pages_text = []
                        for page_idx, (page_img, native_text) in enumerate(pages, start=1):
                            # Fast-path: if it's a digital PDF with embedded text and Exact Transcription is selected
                            if native_text and len(native_text) > 30 and mode == "Exact Transcription":
                                page_text = native_text
                            else:
                                page_text = ""
                                last_error = None
                                for model_name in [
                                    "gemini-3.5-flash-lite",
                                    "gemini-3.8-flash",
                                    "gemini-4-argon",
                                ]:
                                    try:
                                        response = client.models.generate_content(
                                            model=model_name,
                                            contents=[prompt, page_img],
                                        )
                                        page_text = response.text.strip().replace(r"$\rightarrow$", "->")
                                        used_model = model_name
                                        break
                                    except Exception as model_err:
                                        last_error = model_err
                                        err_msg = str(model_err).lower()
                                        if any(k in err_msg for k in ["503", "unavailable", "timeout", "timed out", "deadline"]):
                                            continue
                                        raise

                                if not page_text:
                                    raise last_error or RuntimeError(f"Failed on page {page_idx}")

                            header = f"--- Page {page_idx} ---\n" if len(pages) > 1 else ""
                            all_pages_text.append(header + page_text)

                        extracted_text = "\n\n".join(all_pages_text)
                        st.text_area("Recognized Text", extracted_text, height=280)
                        st.download_button(
                            "Download TXT",
                            data=extracted_text,
                            file_name="extracted_text.txt",
                            mime="text/plain",
                        )
                        st.caption(f"Processed using `{used_model}`")
                        st.download_button(
                            "Download Markdown (.md)",
                            data=extracted_text,
                            file_name="extracted_notes.md",
                            mime="text/markdown",
                        )

                        metrics = compute_metrics(boxes, extracted_text)
                        st.markdown("### Text / Handwriting Metrics (Page 1)")
                        m_cols = st.columns(3)
                        for idx, (k, v) in enumerate(metrics.items()):
                            m_cols[idx % 3].metric(k, v)
                    except Exception as e:
                        st.error(f"Extraction failed: {e}")