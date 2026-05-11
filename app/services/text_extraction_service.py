# app/services/text_extraction_service.py
import pdfplumber
import re
from pypdf import PdfReader

def extract_text(path: str) -> str:
    """Extract text from PDF with better formatting preservation."""
    text = ""
    
    try:
        # Try pdfplumber first (better for formatted text)
        with pdfplumber.open(path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                # Add page marker
                text += f"\n===== Page {page_num + 1} =====\n"
                
                # Extract text with better layout preservation
                page_text = page.extract_text(
                    x_tolerance=2, 
                    y_tolerance=2, 
                    keep_blank_chars=False,
                    use_text_flow=True
                )
                if page_text:
                    text += page_text + "\n"
                
                # Also try to extract tables if present
                for table in page.extract_tables():
                    for row in table:
                        row_text = " | ".join(str(cell) for cell in row if cell and str(cell).strip())
                        if row_text:
                            text += row_text + "\n"
        
        # If pdfplumber fails or returns empty, fallback to pypdf
        if not text.strip():
            raise Exception("pdfplumber returned empty text")
            
    except Exception as e:
        print(f"pdfplumber failed: {e}, falling back to pypdf")
        # Fallback to pypdf
        reader = PdfReader(path)
        for page_num, page in enumerate(reader.pages):
            text += f"\n===== Page {page_num + 1} =====\n"
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    
    # Clean up the text
    text = re.sub(r'\\\(', '(', text)
    text = re.sub(r'\\\)', ')', text)
    text = re.sub(r'(\d+)%\\\)', r'\1%)', text)
    text = re.sub(r'\\\((\d+)%', r'(\1%', text)
    
    return text