import re

def test_regex():
    page_pattern = r"(?:page|pg|p\.|pages|pgs|pp\.)\s*(?:numbers?|nos?\.?)?\s*(\d+(?:\s*(?:,|\band\b|&)\s*\d+)*)"
    fig_pattern = r"(?:fig|figure|diagram)s?\s*(\d+(?:\.\d+)?(?:\s*(?:,|\band\b|&)\s*\d+(?:\.\d+)?)*)"
    
    test_queries = [
        "Explain page numbers 253 and 256.",
        "Explain gears from page number 253.",
        "What is on pages 12, 13 and 45?",
        "Explain Figure 1.5, 1.9, 2.9, etc.",
        "Show me fig 2.3",
        "Explain Robotics"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        page_matches = re.findall(page_pattern, query, re.I)
        fig_matches = re.findall(fig_pattern, query, re.I)
        
        pages = []
        for p_group in page_matches:
            pages.extend([int(p) for p in re.findall(r"\d+", p_group)])
        
        figures = []
        for f_group in fig_matches:
            figures.extend(re.findall(r"\d+(?:\.\d+)?", f_group))
            
        print(f"Detected Pages: {pages}")
        print(f"Detected Figures: {figures}")

if __name__ == "__main__":
    test_regex()
