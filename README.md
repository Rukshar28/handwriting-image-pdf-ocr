# Handwriting, Image & PDF OCR System

A multimodal Optical Character Recognition (OCR) and document analysis web application built with **Streamlit** and **Google Gemini**. It extracts, cleans, and structures handwritten notes, scanned images, and multi-page PDF documents into readable digital text.

---

## Key Features

- **Handwriting Recognition:** Accurately transcribes cursive and print handwritten notes from photos and scans.
- **Image & Document OCR:** Extracts printed text, tables, and structured layouts from standard image formats (`PNG`, `JPG`, `JPEG`, `WEBP`).
- **Multi-Page PDF Processing:** Parses and extracts text across PDF documents.
- **Image Preprocessing:** Uses OpenCV and Pillow to enhance image contrast and readability before inference.
- **Interactive Web Interface:** Clean, responsive UI built with Streamlit for quick uploads, real-time previews, and easy text copying/downloading.

---

## Tech Stack

- **Frontend / UI:** Streamlit
- **AI / Vision Engine:** Google GenAI SDK (`google-genai`)
- **Image & PDF Processing:** OpenCV (`opencv-python`), Pillow (`PIL`), NumPy, PyMuPDF (`pymupdf`)
- **Environment Management:** `python-dotenv`

---

## Project Structure

```text
handwriting-image-pdf-ocr/
├── app.py              # Main Streamlit application and Gemini OCR logic
├── requirements.txt    # Python dependencies
├── .gitignore          # Excludes .env and virtual environment files
└── README.md           # Project documentation
