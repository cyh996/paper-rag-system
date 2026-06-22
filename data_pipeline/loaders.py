import os
from pypdf import PdfReader

def load_pdf(file_path: str):
    pdf = PdfReader(file_path)
    source = os.path.basename(file_path)

    documents = []

    for page_num, page in enumerate(pdf.pages):
        text = page.extract_text()

        if text:
            documents.append({
                "page": page_num+1, 
                "text": text,
                "source":source
            })

    return documents
