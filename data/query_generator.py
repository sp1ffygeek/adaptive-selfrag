import csv
import json
from collections import Counter


def clean_text(text):
    """Clean up text by removing extra whitespace and markdown formatting."""
    if not isinstance(text, str):
        return ""

    # Remove markdown bold markers
    text = text.replace('**', '')

    # Strip leading/trailing whitespace
    text = text.strip()

    # Replace multiple spaces with single space
    text = ' '.join(text.split())

    return text


def process_csv_to_jsonl(input_csv, output_jsonl, report_file='cleaning_report.txt'):
    """
    Process CSV file: remove duplicates, clean data, and convert to JSONL.

    Args:
        input_csv: Path to input CSV file
        output_jsonl: Path to output JSONL file
        report_file: Path to cleaning report file
    """
    questions = []
    duplicate_count = 0
    removed_headers = 0
    empty_questions = 0

    # Read CSV file
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)

        for row in reader:
            question_id = row.get('ID', '').strip()
            domain = row.get('Domain', '').strip()
            question_text = clean_text(row.get('Question Text', ''))

            # Skip if it's a duplicate header row
            if question_id == 'ID' and domain == 'Domain':
                removed_headers += 1
                continue

            # Skip if question is empty
            if not question_text:
                empty_questions += 1
                continue

            questions.append({
                'id': question_id,
                'domain': domain,
                'query': question_text
            })

    # Find and remove duplicates based on query text
    seen_queries = set()
    unique_questions = []
    duplicate_queries = []

    for q in questions:
        query_lower = q['query'].lower()
        if query_lower not in seen_queries:
            seen_queries.add(query_lower)
            unique_questions.append(q)
        else:
            duplicate_queries.append(q)
            duplicate_count += 1

    # Write to JSONL file
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for q in unique_questions:
            # Write in the format: {"query": "..."}
            json_line = json.dumps({"query": q['query']}, ensure_ascii=False)
            f.write(json_line + '\n')

    # Generate cleaning report
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("CSV Cleaning Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total rows processed: {len(questions) + removed_headers + empty_questions}\n")
        f.write(f"Duplicate header rows removed: {removed_headers}\n")
        f.write(f"Empty questions removed: {empty_questions}\n")
        f.write(f"Duplicate questions removed: {duplicate_count}\n")
        f.write(f"Unique questions retained: {len(unique_questions)}\n\n")

        if duplicate_queries:
            f.write("Duplicate Questions Found:\n")
            f.write("-" * 50 + "\n")
            for dup in duplicate_queries:
                f.write(f"ID: {dup['id']}, Domain: {dup['domain']}\n")
                f.write(f"Query: {dup['query']}\n\n")

        # Domain distribution
        domain_counts = Counter(q['domain'] for q in unique_questions)
        f.write("\nDomain Distribution:\n")
        f.write("-" * 50 + "\n")
        for domain, count in sorted(domain_counts.items(), key=lambda x: x[1], reverse=True):
            f.write(f"{domain}: {count}\n")

    print(f"✓ Processed {len(questions) + removed_headers + empty_questions} total rows")
    print(f"✓ Removed {removed_headers} duplicate header rows")
    print(f"✓ Removed {empty_questions} empty questions")
    print(f"✓ Removed {duplicate_count} duplicate questions")
    print(f"✓ Saved {len(unique_questions)} unique questions to {output_jsonl}")
    print(f"✓ Cleaning report saved to {report_file}")


if __name__ == "__main__":
    # File paths
    input_file = "list_questions.csv"
    output_file = "sample_queries.jsonl"

    # Process the CSV file
    process_csv_to_jsonl(input_file, output_file)