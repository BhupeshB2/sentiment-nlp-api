"""
Synthetic Sentiment Dataset Generator
Creates labeled positive/negative/neutral review data.
Run: python data/generate_data.py
"""
import random, csv, os

random.seed(42)

POSITIVE = [
    "Absolutely love this product! Exceeded all my expectations.",
    "Outstanding quality and fast delivery. Will definitely buy again.",
    "This is exactly what I needed. Works perfectly, very happy!",
    "Incredible value for money. Highly recommend to everyone.",
    "Fantastic experience from start to finish. Five stars all the way!",
    "Best purchase I have made this year. Simply amazing.",
    "Superb build quality and excellent customer service.",
    "Very impressed with the performance. Blown away honestly.",
    "Top-notch product. Arrived quickly and works flawlessly.",
    "Genuinely brilliant. Could not be happier with this.",
    "This changed my life. Absolutely phenomenal quality.",
    "Exceptional product. Worth every single penny spent.",
    "Perfect in every way. I am beyond satisfied.",
    "Amazingly good. Would 100% recommend to friends and family.",
    "Great product that delivers on all its promises. Love it.",
    "Delightful experience. Product works better than described.",
    "Remarkable quality, great price. Very satisfied customer here.",
    "Wonderful! Everything arrived in perfect condition and works great.",
    "So glad I bought this. Makes my life so much easier.",
    "Brilliant! Exactly as described. Speedy delivery too.",
]
NEGATIVE = [
    "Terrible product. Broke after just two days of use.",
    "Completely disappointed. Nothing like what was advertised.",
    "Worst purchase ever. Total waste of money, do not buy.",
    "Poor quality and terrible customer service. Very frustrating.",
    "Does not work at all. Sent it back immediately.",
    "Absolute rubbish. Fell apart within a week.",
    "Hugely disappointing. Expected much better for the price.",
    "Defective product and no response from support. Awful.",
    "Complete scam. Nothing like the photos. Disgusting quality.",
    "Broke on first use. Useless product, avoid at all costs.",
    "Dreadful experience from order to delivery. Never again.",
    "So bad I threw it away. Total garbage, waste of time.",
    "Horrible. Stopped working after three days. Very angry.",
    "Faulty and cheaply made. Deeply unsatisfied with this.",
    "Do not buy. Item arrived damaged and support ignored me.",
    "Trash quality. Misleading description. Furious about this.",
    "Fell apart immediately. Refund process is a nightmare too.",
    "Beyond useless. Nothing works as described. Appalling.",
    "Shocking quality. I have never been so disappointed.",
    "Dreadful product. Save your money and look elsewhere.",
]
NEUTRAL = [
    "It is okay, nothing special. Does the job I suppose.",
    "Average product. Works as expected, nothing more.",
    "Decent enough for the price. Not great but not terrible.",
    "Fine product overall. Arrived on time and works adequately.",
    "It does what it says. Not particularly impressed though.",
    "Reasonable quality. Would probably buy again if on sale.",
    "Standard product. Met basic expectations, nothing impressive.",
    "Okay for everyday use. Nothing to write home about.",
    "Mediocre. Works but has some minor issues to be aware of.",
    "Not bad, not great. Somewhere in the middle I would say.",
    "Fairly basic but functional. Does the job adequately.",
    "It is acceptable. Would not strongly recommend or discourage.",
    "Plain and simple. Gets the job done without any fuss.",
    "Adequate product. Delivery was fine, packaging reasonable.",
    "Nothing exciting but it works. Average in every sense.",
    "Passable quality. Does what you would expect for the price.",
    "Can not complain too much. It is what it is.",
    "Works fine I suppose. Nothing to get excited about.",
    "Middle of the road product. Satisfactory for occasional use.",
    "Just average. Neither impressed nor disappointed.",
]

rows = []
augments = [
    ("Really, ", ""), ("", " Strongly agree."), ("Honestly, ", ""),
    ("", " 100% agree."), ("To be clear, ", ""), ("", " Just my opinion."),
]
for texts, label in [(POSITIVE,'positive'),(NEGATIVE,'negative'),(NEUTRAL,'neutral')]:
    for text in texts:
        rows.append({'text': text, 'label': label})
        for pre, suf in random.sample(augments, 3):
            rows.append({'text': pre + text + suf, 'label': label})

random.shuffle(rows)
os.makedirs('data', exist_ok=True)
with open('data/reviews.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['text','label'])
    w.writeheader(); w.writerows(rows)
print(f"Dataset saved: {len(rows)} reviews")
from collections import Counter
print(Counter(r['label'] for r in rows))
