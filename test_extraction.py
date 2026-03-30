import fitz
import re

def extract_image_from_pdf(pdf_path, page_num, fig_label=None):
    try:
        doc = fitz.open(pdf_path)
        target_doc = doc
        target_page_idx = page_num - 1
        caption_rect = None
        
        if fig_label:
            # We want to find a block where the text starts with Figure/Fig fig_label
            caption_pattern = re.compile(rf"^(?:Figure|Fig\.?|FIG\.?)\s*{re.escape(fig_label)}\b", re.IGNORECASE)
            
            for i in range(len(doc)):
                page = doc[i]
                blocks = page.get_text("dict")["blocks"]
                for b in blocks:
                    if "lines" in b:
                        # Reconstruct text of the block to check if it's a caption
                        block_text = " ".join([
                            "".join([s["text"] for s in l["spans"]])
                            for l in b["lines"]
                        ]).strip()
                        
                        if caption_pattern.search(block_text):
                            target_page_idx = i
                            # Get the rect of the exact label string in this block
                            # Find the label text that matched
                            match = caption_pattern.search(block_text)
                            if match:
                                label_text = match.group(0)
                                rects = page.search_for(label_text)
                                if rects:
                                    caption_rect = rects[0]
                                    print(f"Found caption on page {i} for {fig_label}: {block_text[:50]}")
                                    break
                if caption_rect: break
        
        print(f"Target page: {target_page_idx}, Caption rect: {caption_rect}")
        if target_doc is None: return None

        page = target_doc[target_page_idx]
        best_image_bytes = None
        
        if caption_rect:
            image_info_list = page.get_image_info(xrefs=True)
            if image_info_list:
                best_img_info = None
                min_distance = float('inf')
                
                for img_info in image_info_list:
                    if img_info["width"] < 50 or img_info["height"] < 50:
                        continue
                    bbox = fitz.Rect(img_info["bbox"])
                    distance_y = caption_rect.y0 - bbox.y1
                    if -50 <= distance_y <= 300: 
                        if abs(distance_y) < min_distance:
                            min_distance = abs(distance_y)
                            best_img_info = img_info
                
                if best_img_info:
                    print("Found bitmap image")
                    xref = best_img_info["xref"]
                    pix = target_doc.extract_image(xref)
                    best_image_bytes = pix["image"]
            
            if not best_image_bytes:
                print("Cropping vector region")
                crop_rect = fitz.Rect(
                    0, 
                    max(0, caption_rect.y0 - 250), # 450 is a bit too large, 250 is usually safe
                    page.rect.width,               
                    caption_rect.y1 + 10           
                )
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=crop_rect)
                best_image_bytes = pix.tobytes()
                
            if best_image_bytes:
                return best_image_bytes
        else:
            print("No caption rect found, trying largest image fallback")
            
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == '__main__':
    extract_image_from_pdf('highlight_exact.pdf', 1, '1.9')
