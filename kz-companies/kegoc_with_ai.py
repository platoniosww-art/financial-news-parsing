import csv
from transformers import pipeline

def summarize_text(text, summarizer):
    """Summarizes text with adaptive max_length to avoid warnings."""
    input_length = len(text.split())  # Count words
    max_len = min(max(10, input_length // 2), 50)  # Ensure reasonable length

    summary = summarizer(text, max_length=max_len, min_length=5, do_sample=False)
    return summary[0]['summary_text']

def process_csv(input_file, output_file):
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn", device=0)


    
    with open(input_file, newline='', encoding='utf-8') as csvfile:
        reader = csv.DictReader(csvfile)
        rows = []
        
        for row in reader:
            row['details'] = summarize_text(row['details'], summarizer)
            rows.append(row)
    
    with open(output_file, mode='w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['id', 'date', 'title', 'details']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

# Usage
process_csv("news.csv", "output.csv")
