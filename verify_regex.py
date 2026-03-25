import re

def extract_page_numbers(query):
    # Matches "page 253", "page numbers 253 and 256", "page no 25", etc.
    matches = re.findall(r"page(?:\s+numbers?|\s+no\.?)?\s*([\d\s,und&]+)", query, re.I)
    p_nums = []
    for m in matches:
        nums = re.findall(r"\d+", m)
        p_nums.extend([int(n) for n in nums])
    return sorted(list(set(p_nums)))

test_queries = [
    "Explain page numbers 253 and 256.",
    "Explain gears from page number 253.",
    "What is on page 10?",
    "Check pages 1, 2, and 5",
    "Compare page no. 20 with page no 30",
    "explain something from page 100 & 101"
]

for q in test_queries:
    nums = extract_page_numbers(q)
    print(f"Query: '{q}' -> Extracted: {nums}")
