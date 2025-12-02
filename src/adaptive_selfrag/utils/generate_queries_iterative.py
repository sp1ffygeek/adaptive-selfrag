"""
Iterative Query Generation Helper Script

This script helps organize queries generated using Method 2 (Iterative Generation).
It processes batches sequentially and tracks progress.

Usage:
    python generate_queries_iterative.py progress  # Show progress
    python generate_queries_iterative.py next      # Get next batch prompt
    python generate_queries_iterative.py prompt 5  # Get specific batch prompt
    python generate_queries_iterative.py combine   # Combine all batches
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
import sys


class IterativeQueryGenerator:
    """Manages iterative batch-based query generation."""

    def __init__(self, output_dir: str = "data/raw/batches"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.processed_dir = Path("data/processed")
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        # Batch configuration (50 batches for 5000 queries)
        self.batches = [
            # Phase 1: Science (Batches 1-10)
            {"id": 1, "topic": "Science - Physics & Chemistry", "type": "factual", "phase": 1},
            {"id": 2, "topic": "Science - Biology & Earth Science", "type": "factual", "phase": 1},
            {"id": 3, "topic": "Science - How Things Work", "type": "explanation", "phase": 1},
            {"id": 4, "topic": "Science - Comparisons", "type": "comparison", "phase": 1},
            {"id": 5, "topic": "Science - Complex Multi-Step", "type": "complex", "phase": 1},
            {"id": 6, "topic": "Science - Applications", "type": "applied", "phase": 1},
            {"id": 7, "topic": "Science - Processes", "type": "explanation", "phase": 1},
            {"id": 8, "topic": "Science - Analysis", "type": "analytical", "phase": 1},
            {"id": 9, "topic": "Science - Problem Solving", "type": "complex", "phase": 1},
            {"id": 10, "topic": "Science - Mixed Review", "type": "mixed", "phase": 1},

            # Phase 2: Technology (Batches 11-20)
            {"id": 11, "topic": "Technology - Basics & Definitions", "type": "factual", "phase": 2},
            {"id": 12, "topic": "Technology - Hardware & Software", "type": "factual", "phase": 2},
            {"id": 13, "topic": "Technology - How It Works", "type": "explanation", "phase": 2},
            {"id": 14, "topic": "Technology - Processes", "type": "explanation", "phase": 2},
            {"id": 15, "topic": "Technology - Comparisons", "type": "comparison", "phase": 2},
            {"id": 16, "topic": "Technology - Tools & Platforms", "type": "comparison", "phase": 2},
            {"id": 17, "topic": "Technology - Troubleshooting", "type": "analytical", "phase": 2},
            {"id": 18, "topic": "Technology - Security & Privacy", "type": "explanation", "phase": 2},
            {"id": 19, "topic": "Technology - Architecture", "type": "complex", "phase": 2},
            {"id": 20, "topic": "Technology - Future & Trends", "type": "analytical", "phase": 2},

            # Phase 3: History (Batches 21-30)
            {"id": 21, "topic": "History - Ancient Civilizations", "type": "temporal", "phase": 3},
            {"id": 22, "topic": "History - Medieval to Modern", "type": "temporal", "phase": 3},
            {"id": 23, "topic": "History - Causes of Events", "type": "analytical", "phase": 3},
            {"id": 24, "topic": "History - Effects & Consequences", "type": "analytical", "phase": 3},
            {"id": 25, "topic": "History - Comparisons", "type": "comparison", "phase": 3},
            {"id": 26, "topic": "History - Wars & Conflicts", "type": "explanation", "phase": 3},
            {"id": 27, "topic": "History - Cultural Movements", "type": "explanation", "phase": 3},
            {"id": 28, "topic": "History - Key Figures", "type": "factual", "phase": 3},
            {"id": 29, "topic": "History - Significance", "type": "analytical", "phase": 3},
            {"id": 30, "topic": "History - Timelines", "type": "temporal", "phase": 3},

            # Phase 4: Health & Medicine (Batches 31-40)
            {"id": 31, "topic": "Health - Conditions & Diseases", "type": "factual", "phase": 4},
            {"id": 32, "topic": "Health - Symptoms & Diagnosis", "type": "factual", "phase": 4},
            {"id": 33, "topic": "Health - Treatments", "type": "explanation", "phase": 4},
            {"id": 34, "topic": "Health - Medications", "type": "comparison", "phase": 4},
            {"id": 35, "topic": "Health - Prevention", "type": "explanation", "phase": 4},
            {"id": 36, "topic": "Health - Nutrition", "type": "factual", "phase": 4},
            {"id": 37, "topic": "Health - Anatomy", "type": "factual", "phase": 4},
            {"id": 38, "topic": "Health - Physiology", "type": "explanation", "phase": 4},
            {"id": 39, "topic": "Health - Mental Health", "type": "explanation", "phase": 4},
            {"id": 40, "topic": "Health - Medical Research", "type": "analytical", "phase": 4},

            # Phase 5: Mixed Domains (Batches 41-50)
            {"id": 41, "topic": "Geography - Physical", "type": "factual", "phase": 5},
            {"id": 42, "topic": "Geography - Human & Cultural", "type": "explanation", "phase": 5},
            {"id": 43, "topic": "Business & Economics - Basics", "type": "factual", "phase": 5},
            {"id": 44, "topic": "Business & Economics - Concepts", "type": "explanation", "phase": 5},
            {"id": 45, "topic": "Arts & Culture - Overview", "type": "factual", "phase": 5},
            {"id": 46, "topic": "Arts & Culture - Movements", "type": "explanation", "phase": 5},
            {"id": 47, "topic": "Social Sciences - Psychology", "type": "explanation", "phase": 5},
            {"id": 48, "topic": "Social Sciences - Sociology", "type": "analytical", "phase": 5},
            {"id": 49, "topic": "General Knowledge - Mixed", "type": "mixed", "phase": 5},
            {"id": 50, "topic": "General Knowledge - Miscellaneous", "type": "mixed", "phase": 5},
        ]

    def get_next_batch(self) -> Optional[Dict]:
        """Get the next batch that needs to be generated."""
        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if not batch_file.exists():
                return batch
        return None

    def get_batch_info(self, batch_id: int) -> Optional[Dict]:
        """Get information about a specific batch."""
        for batch in self.batches:
            if batch['id'] == batch_id:
                return batch
        return None

    def show_progress(self):
        """Display generation progress."""
        completed = 0
        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if batch_file.exists():
                completed += 1

        print("=" * 70)
        print("📊 QUERY GENERATION PROGRESS")
        print("=" * 70)
        print(f"\nCompleted: {completed}/50 batches ({completed * 2}%)")
        print(f"Queries generated: {completed * 100}/5000 ({completed * 2}%)")
        print(f"Remaining: {50 - completed} batches ({(50 - completed) * 100} queries)")

        # Show phase progress
        phase_progress = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if batch_file.exists():
                phase_progress[batch['phase']] += 1

        print("\nProgress by Phase:")
        phases = {
            1: "Science",
            2: "Technology",
            3: "History",
            4: "Health & Medicine",
            5: "Mixed Domains"
        }
        for phase_id, phase_name in phases.items():
            progress = phase_progress[phase_id]
            bar = "█" * progress + "░" * (10 - progress)
            print(f"  Phase {phase_id} - {phase_name:20s}: [{bar}] {progress}/10")

        print("\n" + "=" * 70)

    def get_prompt_for_batch(self, batch_id: int) -> Optional[str]:
        """Generate the prompt for a specific batch."""
        batch = self.get_batch_info(batch_id)
        if not batch:
            return None

        prompt = f"""Generate exactly 100 high-quality questions for a retrieval-augmented generation (RAG) system.

BATCH: {batch['id']}/50 - {batch['topic']} - {batch['type'].title()} Questions

Requirements:
✓ Exactly 100 questions
✓ All questions about {batch['topic'].lower()}
✓ Focus on {batch['type']} style questions
✓ Vary complexity: 30% simple, 50% medium, 20% complex
✓ Natural language that real users would ask
✓ Each question should be unique and distinct
✓ Mix of short (5-10 words) and longer (10-20 words) questions

Output format (JSONL - one question per line):
{{"query": "question here"}}
{{"query": "another question"}}

Now generate all 100 questions following this exact format.
"""
        return prompt

    def process_batch_file(self, batch_id: int) -> int:
        """Process a batch file and extract queries."""
        batch = self.get_batch_info(batch_id)
        if not batch:
            print(f"❌ Batch {batch_id} not found")
            return 0

        batch_file = self.output_dir / f"batch_{batch_id:02d}.txt"
        if not batch_file.exists():
            print(f"❌ File not found: {batch_file}")
            return 0

        print(f"Processing Batch {batch_id:02d}: {batch['topic']}...")

        queries = []
        with open(batch_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # Parse JSONL format
        lines = content.strip().split('\n')
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            try:
                data = json.loads(line)
                if 'query' in data:
                    queries.append(data['query'])
                elif 'question' in data:
                    queries.append(data['question'])
            except json.JSONDecodeError:
                # Try as plain text
                if line and not line.startswith('{'):
                    queries.append(line)

        print(f"  ✓ Extracted {len(queries)} queries")

        # Remove duplicates within batch
        unique_queries = list(dict.fromkeys(queries))
        if len(queries) != len(unique_queries):
            print(f"  ⚠️  Removed {len(queries) - len(unique_queries)} duplicates")

        return len(unique_queries)

    def combine_all_batches(self):
        """Combine all processed batches into final output."""
        print("\n" + "=" * 70)
        print("📦 COMBINING ALL BATCHES")
        print("=" * 70 + "\n")

        all_queries = []
        batch_stats = []

        # First pass: collect statistics
        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if not batch_file.exists():
                print(f"⚠️  Skipping missing Batch {batch['id']}: {batch['topic']}")
                continue

            count = self.process_batch_file(batch['id'])
            batch_stats.append({
                'batch': batch['id'],
                'topic': batch['topic'],
                'count': count,
                'phase': batch['phase']
            })

        # Second pass: combine all queries
        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if not batch_file.exists():
                continue

            with open(batch_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        if 'query' in data:
                            all_queries.append(data['query'])
                        elif 'question' in data:
                            all_queries.append(data['question'])
                    except json.JSONDecodeError:
                        pass

        # Remove global duplicates
        unique_queries = list(dict.fromkeys(all_queries))

        # Save combined output
        output_file = self.processed_dir / "generated_queries_all.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for query in unique_queries:
                json.dump({"query": query}, f, ensure_ascii=False)
                f.write('\n')

        print(f"\n✅ Combined output saved to: {output_file}")
        print(f"📊 Total unique queries: {len(unique_queries):,}")
        print(f"📉 Duplicates removed: {len(all_queries) - len(unique_queries):,}")

        # Print statistics
        print("\n📈 Batch Statistics:")
        print(f"{'Batch':<8} {'Topic':<42} {'Count':<6}")
        print("-" * 70)
        for stat in batch_stats:
            print(f"  {stat['batch']:02d}     {stat['topic'][:40]:<40} {stat['count']:>3}")

        print("\n📊 Phase Totals:")
        phase_totals = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for stat in batch_stats:
            phase_totals[stat['phase']] += stat['count']

        phases = {
            1: "Science",
            2: "Technology",
            3: "History",
            4: "Health & Medicine",
            5: "Mixed Domains"
        }
        for phase_id, phase_name in phases.items():
            print(f"  Phase {phase_id} - {phase_name:20s}: {phase_totals[phase_id]:>4} queries")

        return len(unique_queries)


def main():
    """Main entry point."""
    generator = IterativeQueryGenerator()

    if len(sys.argv) > 1:
        command = sys.argv[1]

        if command == "progress":
            generator.show_progress()

        elif command == "next":
            next_batch = generator.get_next_batch()
            if next_batch:
                print("=" * 70)
                print(f"📝 NEXT BATCH TO GENERATE")
                print("=" * 70)
                print(f"\nBatch {next_batch['id']}/50")
                print(f"Topic: {next_batch['topic']}")
                print(f"Type: {next_batch['type'].title()}")
                print(f"Phase: {next_batch['phase']}")
                print(f"\n📋 Prompt to use with Claude:\n")
                print(generator.get_prompt_for_batch(next_batch['id']))
                print(f"\n💾 Save Claude's output to:")
                print(f"   {generator.output_dir}/batch_{next_batch['id']:02d}.txt")
                print("\n" + "=" * 70)
            else:
                print("✅ All batches completed!")
                generator.show_progress()

        elif command == "prompt":
            if len(sys.argv) > 2:
                try:
                    batch_id = int(sys.argv[2])
                    prompt = generator.get_prompt_for_batch(batch_id)
                    if prompt:
                        print(prompt)
                    else:
                        print(f"❌ Batch {batch_id} not found (valid range: 1-50)")
                except ValueError:
                    print("❌ Batch ID must be a number")
            else:
                print("Usage: python generate_queries_iterative.py prompt <batch_id>")
                print("Example: python generate_queries_iterative.py prompt 5")

        elif command == "combine":
            total = generator.combine_all_batches()
            print(f"\n✅ Successfully combined {total:,} unique queries!")
            print(f"\n🚀 Next steps:")
            print(f"   1. Collect training data:")
            print(f"      dwl-selfrag collect \\")
            print(f"          --queries data/processed/generated_queries_all.jsonl \\")
            print(f"          --output data/processed/training_data.jsonl")
            print(f"\n   2. Train model:")
            print(f"      dwl-selfrag train \\")
            print(f"          --data data/processed/training_data.jsonl \\")
            print(f"          --output models/final/ \\")
            print(f"          --epochs 50")

        else:
            print(f"❌ Unknown command: {command}")
            print("\nAvailable commands:")
            print("  progress    - Show current progress")
            print("  next        - Get prompt for next batch")
            print("  prompt <id> - Get prompt for specific batch")
            print("  combine     - Combine all batches into final output")

    else:
        print("=" * 70)
        print("🤖 ITERATIVE QUERY GENERATION HELPER")
        print("=" * 70)
        print("\nCommands:")
        print("  python generate_queries_iterative.py progress")
        print("      Show current progress")
        print()
        print("  python generate_queries_iterative.py next")
        print("      Get prompt for next batch to generate")
        print()
        print("  python generate_queries_iterative.py prompt <batch_id>")
        print("      Get prompt for specific batch (1-50)")
        print()
        print("  python generate_queries_iterative.py combine")
        print("      Combine all batches into final output")
        print()
        print("Quick start:")
        print("  1. Run: python generate_queries_iterative.py next")
        print("  2. Copy prompt → Give to Claude → Save output")
        print("  3. Repeat 50 times")
        print("  4. Run: python generate_queries_iterative.py combine")
        print("=" * 70)
