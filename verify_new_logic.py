import re

def test_page_detection(query):
    print(f"\nQuery: {query}")
    page_nums = []
    # Find all numbers that follow page-related keywords
    # This is the EXACT regex from the code
    page_mentions = re.findall(r"(?:pages?|pgs?|pp\.|page\s+numbers?)\s*(\d+(?:(?:\s*(?:,|\band\b|&)\s*)\d+)*)", query, re.I)
    print(f"Mentions matched: {page_mentions}")
    for mention in page_mentions:
        # Extract individual numbers from the matched group
        nums = re.findall(r"\d+", mention)
        page_nums.extend([int(n) for n in nums])
    
    target_pages = sorted(list(set(page_nums)))
    print(f"Target Pages: {target_pages}")
    return target_pages

# Test cases
test_cases = [
    "Explain page 253",
    "Explain pages 253 and 256",
    "Explain page numbers 253, 256 and 259",
    "What are gears on pg 253",
    "See p. 5 and pp. 10-12", # Regex currently doesn't handle ranges with hyphen explicitly without re.findall(r"\d+")
    "Explain gears from page number 253",
    "Explain Figure 2.3 from page 12"
]

results = []
for test in test_cases:
    results.append(test_page_detection(test))

# Explicit check for ranges if needed
assert 253 in results[0]
assert 253 in results[1] and 256 in results[1]
assert 253 in results[2] and 256 in results[2] and 259 in results[2]
assert 12 in results[6]

print("\n--- Summary ---")
print("Page detection tests passed.")
