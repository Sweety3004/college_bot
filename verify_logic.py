import re

# Test Regex
queries = ["show figure 1.5", "fig 2", "image 3.1", "extract image 4", "tell me about robotics"]
regex = r"(?:show|fig\.?|figure|image)\s*([\d\.]+)"

print("Regex Matches:")
for q in queries:
    match = re.search(regex, q, re.IGNORECASE)
    print(f"'{q}' -> {match.group(1) if match else 'None'}")

# Test Source Attribution Logic
class MockDoc:
    def __init__(self, page, source):
        self.metadata = {"page": page, "source": source}

results = [
    MockDoc(1, "Robotic.pdf"),
    MockDoc(1, "Robotic.pdf"), # Duplicate
    MockDoc(2, "Robotic.pdf"),
    MockDoc(5, "AI_Intro.pdf")
]

from collections import defaultdict
sources_map = defaultdict(set)
for doc in results:
    src = doc.metadata.get("source", "PDF")
    pg = doc.metadata.get("page", "N/A")
    sources_map[src].add(str(pg))

source_info = []
for src, pgs in sources_map.items():
    sorted_pgs = sorted(list(pgs), key=lambda x: int(x) if x.isdigit() else 999)
    pg_label = "page" if len(sorted_pgs) == 1 else "pages"
    source_info.append(f"{src} ({pg_label}: {', '.join(sorted_pgs)})")

print("\nSource Attribution:")
print(f"Sources: {', '.join(source_info)}")
