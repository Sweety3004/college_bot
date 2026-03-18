import fitz
from PIL import Image
import io

def extract_figures(pdf_path):
    figures = []

    doc = fitz.open(pdf_path)

    for page_index in range(len(doc)):
        page = doc.load_page(page_index)

        images = page.get_images(full=True)

        for img_index, img in enumerate(images):

            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]

            image = Image.open(io.BytesIO(image_bytes))

            figures.append({
                "page": page_index + 1,
                "image": image
            })

    return figures