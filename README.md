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
```

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Rukshar28/handwriting-image-pdf-ocr.git
cd handwriting-image-pdf-ocr
```

### 2. Create and Activate a Virtual Environment
**Windows (PowerShell):**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory and add your Google Gemini API key:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

---

## Running the Application

Start the Streamlit server from your terminal:
```bash
streamlit run app.py
```
The app will open automatically in your default browser at `http://localhost:8501`.

---

## Usage

1. Launch the application and upload a handwritten note image, scanned document, or PDF file.
2. Select your desired extraction or analysis mode.
3. View the extracted text side-by-side with your uploaded file and copy or download the output.
