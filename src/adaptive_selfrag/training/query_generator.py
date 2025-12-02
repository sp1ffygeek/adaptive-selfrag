"""
Query generation module for creating training datasets.

This module provides tools for iterative generation of high-quality training queries
organized by topic, type, and complexity.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import anthropic
from loguru import logger


class IterativeQueryGenerator:
    """
    Manages iterative batch-based query generation.

    Provides structured approach to generating 5000 queries in 50 organized batches
    across 5 phases: Science, Technology, History, Health & Medicine, and Mixed Domains.
    """


    def __init__(self, output_dir: str = "data/raw/batches"):
        """
        Initialize the query generator.

        Args:
            output_dir: Directory to store batch files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.processed_dir = Path("data/processed")
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Initialized IterativeQueryGenerator with output: {self.output_dir}")

        # Batch configuration (50 batches for 5000 queries)
        self.batches = self._initialize_batches()

    def auto_generate_batch(self, batch_id: int, api_key: Optional[str] = None) -> bool:
        """
        Automatically generate a batch using Claude API.

        Args:
            batch_id: Batch number to generate
            api_key: Anthropic API key (uses ANTHROPIC_API_KEY env var if not provided)

        Returns:
            True if successful, False otherwise
        """
        batch = self.get_batch_info(batch_id)
        if not batch:
            logger.error(f"Batch {batch_id} not found")
            return False

        # Check if batch already exists
        batch_file = self.output_dir / f"batch_{batch_id:02d}.txt"
        if batch_file.exists():
            logger.warning(f"Batch {batch_id} already exists, skipping")
            return False

        # Get API key
        key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not key:
            logger.error("No API key provided. Set ANTHROPIC_API_KEY environment variable or pass api_key parameter")
            return False

        # Generate prompt
        prompt = self.get_prompt_for_batch(batch_id)
        logger.info(f"Generating batch {batch_id}: {batch['topic']}")

        try:
            # Initialize Claude client
            client = anthropic.Anthropic(api_key=key)

            # Call Claude API
            logger.debug(f"Calling Claude API for batch {batch_id}...")
            message = client.messages.create(
                model="claude-sonnet-4-5-20250929",
                max_tokens=8000,
                temperature=1.0,
                messages=[{"role": "user", "content": prompt}]
            )

            # Extract response
            response_text = message.content[0].text

            # Save to file
            with open(batch_file, 'w', encoding='utf-8') as f:
                f.write(response_text)

            logger.success(f"Batch {batch_id} generated and saved to: {batch_file}")

            # Validate the output
            query_count = self.process_batch_file(batch_id)
            if query_count < 90:  # Allow some tolerance
                logger.warning(f"Batch {batch_id} only contains {query_count} queries (expected 100)")

            return True

        except anthropic.APIError as e:
            logger.error(f"Claude API error for batch {batch_id}: {e}")
            return False
        except Exception as e:
            logger.error(f"Error generating batch {batch_id}: {e}")
            return False

    def auto_generate_all_batches(
            self,
            api_key: Optional[str] = None,
            start_batch: int = 1,
            end_batch: Optional[int] = None,
            delay_seconds: float = 1.0
    ) -> Dict:
        """
        Automatically generate multiple batches using Claude API.

        Args:
            api_key: Anthropic API key
            start_batch: Starting batch number (default: 1)
            end_batch: Ending batch number (default: 50)
            delay_seconds: Delay between API calls to respect rate limits

        Returns:
            Dict with generation statistics
        """
        import time

        if end_batch is None:
            end_batch = len(self.batches)

        logger.info("=" * 70)
        logger.info("AUTOMATED BATCH GENERATION")
        logger.info("=" * 70)
        logger.info(f"Generating batches {start_batch} to {end_batch}")
        logger.info(f"Delay between calls: {delay_seconds}s")

        successful = 0
        failed = 0
        skipped = 0

        for batch_id in range(start_batch, end_batch + 1):
            logger.info(f"\n[Batch {batch_id}/{end_batch}]")

            # Check if already exists
            batch_file = self.output_dir / f"batch_{batch_id:02d}.txt"
            if batch_file.exists():
                logger.info(f"Batch {batch_id} already exists, skipping")
                skipped += 1
                continue

            # Generate batch
            success = self.auto_generate_batch(batch_id, api_key=api_key)

            if success:
                successful += 1
                logger.success(f"✓ Batch {batch_id} completed")
            else:
                failed += 1
                logger.error(f"✗ Batch {batch_id} failed")

            # Rate limiting delay (except for last batch)
            if batch_id < end_batch:
                logger.debug(f"Waiting {delay_seconds}s before next batch...")
                time.sleep(delay_seconds)

        # Summary
        logger.info("\n" + "=" * 70)
        logger.info("GENERATION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Successful: {successful}")
        logger.info(f"Failed: {failed}")
        logger.info(f"Skipped: {skipped}")
        logger.info(f"Total: {successful + failed + skipped}")

        if failed == 0:
            logger.success("All batches generated successfully!")
        else:
            logger.warning(f"{failed} batches failed - you may need to regenerate them")

        return {
            'successful': successful,
            'failed': failed,
            'skipped': skipped,
            'total': successful + failed + skipped
        }

    def _initialize_batches(self) -> List[Dict]:
        """Initialize the 50 batch configurations."""
        return [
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
        """
        Get the next batch that needs to be generated.

        Returns:
            Batch info dict or None if all batches complete
        """
        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if not batch_file.exists():
                logger.debug(f"Next batch to generate: {batch['id']}")
                return batch

        logger.info("All batches completed!")
        return None

    def get_batch_info(self, batch_id: int) -> Optional[Dict]:
        """
        Get information about a specific batch.

        Args:
            batch_id: Batch number (1-50)

        Returns:
            Batch info dict or None if not found
        """
        for batch in self.batches:
            if batch['id'] == batch_id:
                return batch

        logger.warning(f"Batch {batch_id} not found")
        return None

    def get_progress_stats(self) -> Dict:
        """
        Get current progress statistics.

        Returns:
            Dict with completion stats
        """
        completed = 0
        phase_progress = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}

        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if batch_file.exists():
                completed += 1
                phase_progress[batch['phase']] += 1

        return {
            'completed': completed,
            'total': len(self.batches),
            'percentage': (completed / len(self.batches)) * 100,
            'queries_generated': completed * 100,
            'queries_total': len(self.batches) * 100,
            'remaining': len(self.batches) - completed,
            'phase_progress': phase_progress
        }

    def get_prompt_for_batch(self, batch_id: int) -> Optional[str]:
        """
        Generate the prompt for a specific batch.

        Args:
            batch_id: Batch number (1-50)

        Returns:
            Formatted prompt string or None if batch not found
        """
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

        logger.debug(f"Generated prompt for batch {batch_id}")
        return prompt

    def process_batch_file(self, batch_id: int) -> int:
        """
        Process a batch file and extract queries.

        Args:
            batch_id: Batch number

        Returns:
            Number of unique queries extracted
        """
        batch = self.get_batch_info(batch_id)
        if not batch:
            return 0

        batch_file = self.output_dir / f"batch_{batch_id:02d}.txt"
        if not batch_file.exists():
            logger.warning(f"Batch file not found: {batch_file}")
            return 0

        logger.debug(f"Processing batch {batch_id}: {batch['topic']}")

        queries = []
        try:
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

            # Remove duplicates within batch
            unique_queries = list(dict.fromkeys(queries))

            if len(queries) != len(unique_queries):
                logger.debug(f"Removed {len(queries) - len(unique_queries)} duplicates from batch {batch_id}")

            logger.info(f"Batch {batch_id:02d}: Extracted {len(unique_queries)} queries")
            return len(unique_queries)

        except Exception as e:
            logger.error(f"Error processing batch {batch_id}: {e}")
            return 0

    def combine_all_batches(self, output_file: str) -> int:
        """
        Combine all processed batches into final output.

        Args:
            output_file: Path to save combined queries

        Returns:
            Number of unique queries combined
        """
        logger.info("Combining all batches...")

        all_queries = []
        batch_stats = []

        # Process each batch
        for batch in self.batches:
            batch_file = self.output_dir / f"batch_{batch['id']:02d}.txt"
            if not batch_file.exists():
                logger.debug(f"Skipping missing batch {batch['id']}")
                continue

            count = self.process_batch_file(batch['id'])
            if count > 0:
                batch_stats.append({
                    'batch': batch['id'],
                    'topic': batch['topic'],
                    'count': count,
                    'phase': batch['phase']
                })

                # Collect queries
                try:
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
                                continue
                except Exception as e:
                    logger.error(f"Error reading batch {batch['id']}: {e}")

        # Remove global duplicates
        unique_queries = list(dict.fromkeys(all_queries))
        duplicates_removed = len(all_queries) - len(unique_queries)

        if duplicates_removed > 0:
            logger.info(f"Removed {duplicates_removed:,} duplicate queries across batches")

        # Save combined output
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                for query in unique_queries:
                    json.dump({"query": query}, f, ensure_ascii=False)
                    f.write('\n')

            logger.success(f"Combined output saved to: {output_path}")
            logger.info(f"Total unique queries: {len(unique_queries):,}")

            # Log statistics
            self._log_batch_statistics(batch_stats)

            return len(unique_queries)

        except Exception as e:
            logger.error(f"Error saving combined output: {e}")
            return 0

    def _log_batch_statistics(self, batch_stats: List[Dict]):
        """Log detailed batch statistics."""
        if not batch_stats:
            return

        logger.info("Batch statistics:")
        for stat in batch_stats:
            logger.info(f"  Batch {stat['batch']:02d} ({stat['topic'][:40]:40s}): {stat['count']:3d} queries")

        # Phase totals
        phase_totals = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for stat in batch_stats:
            phase_totals[stat['phase']] += stat['count']

        logger.info("Phase totals:")
        phases = {
            1: "Science",
            2: "Technology",
            3: "History",
            4: "Health & Medicine",
            5: "Mixed Domains"
        }
        for phase_id, phase_name in phases.items():
            if phase_totals[phase_id] > 0:
                logger.info(f"  Phase {phase_id} - {phase_name:20s}: {phase_totals[phase_id]:4d} queries")


def show_generation_progress(generator: IterativeQueryGenerator):
    """
    Display generation progress in a formatted way.

    Args:
        generator: IterativeQueryGenerator instance
    """
    stats = generator.get_progress_stats()

    logger.info("=" * 70)
    logger.info("QUERY GENERATION PROGRESS")
    logger.info("=" * 70)
    logger.info(f"Completed: {stats['completed']}/50 batches ({stats['percentage']:.0f}%)")
    logger.info(f"Queries: {stats['queries_generated']}/5000")
    logger.info(f"Remaining: {stats['remaining']} batches")

    logger.info("\nProgress by Phase:")
    phases = {
        1: "Science",
        2: "Technology",
        3: "History",
        4: "Health & Medicine",
        5: "Mixed Domains"
    }

    for phase_id, phase_name in phases.items():
        progress = stats['phase_progress'][phase_id]
        bar = "█" * progress + "░" * (10 - progress)
        logger.info(f"  Phase {phase_id} - {phase_name:20s}: [{bar}] {progress}/10")

    logger.info("=" * 70)


def get_next_batch_prompt(generator: IterativeQueryGenerator):
    """
    Get and display the next batch prompt.

    Args:
        generator: IterativeQueryGenerator instance
    """
    next_batch = generator.get_next_batch()

    if not next_batch:
        logger.success("All batches completed!")
        show_generation_progress(generator)
        return

    logger.info("=" * 70)
    logger.info("NEXT BATCH TO GENERATE")
    logger.info("=" * 70)
    logger.info(f"Batch: {next_batch['id']}/50")
    logger.info(f"Topic: {next_batch['topic']}")
    logger.info(f"Type: {next_batch['type'].title()}")
    logger.info(f"Phase: {next_batch['phase']}")

    prompt = generator.get_prompt_for_batch(next_batch['id'])

    print("\n" + "=" * 70)
    print("PROMPT FOR CLAUDE")
    print("=" * 70)
    print(prompt)
    print("=" * 70)

    logger.info(f"\nSave Claude's output to: data/raw/batches/batch_{next_batch['id']:02d}.txt")


def combine_all_batches(generator: IterativeQueryGenerator, output_file: str) -> int:
    """
    Combine all batches into final output.

    Args:
        generator: IterativeQueryGenerator instance
        output_file: Output file path

    Returns:
        Number of queries combined
    """
    logger.info("=" * 70)
    logger.info("COMBINING ALL BATCHES")
    logger.info("=" * 70)

    total = generator.combine_all_batches(output_file)

    if total > 0:
        logger.success(f"Successfully combined {total:,} unique queries")
    else:
        logger.warning("No queries found to combine")

    return total