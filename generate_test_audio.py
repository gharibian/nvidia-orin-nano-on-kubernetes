#!/usr/bin/env python3
"""
Generate test audio files with real speech for Whisper STT load testing.
Uses Google Text-to-Speech to create audio files with actual spoken content.

Usage:
    python generate_test_audio.py --output test_audio --count 20
"""

import argparse
import logging
import time
import subprocess
from pathlib import Path

from gtts import gTTS
import random

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Sample sentences for generating varied speech
SAMPLE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog near the river.",
    "Machine learning models require large amounts of training data to perform well.",
    "Speech recognition technology has improved dramatically in recent years.",
    "The weather forecast predicts rain and thunderstorms for the weekend.",
    "Artificial intelligence is transforming how we interact with computers.",
    "Please remember to save your work before closing the application.",
    "The conference will be held in San Francisco next month.",
    "Customer satisfaction is our highest priority at this company.",
    "The research team published their findings in a peer reviewed journal.",
    "Renewable energy sources are becoming more cost effective every year.",
    "The new software update includes several important security patches.",
    "Online education has expanded access to learning opportunities worldwide.",
    "The restaurant offers a wide variety of international cuisines.",
    "Data privacy regulations are becoming stricter across many countries.",
    "The concert tickets sold out within minutes of going on sale.",
    "Remote work has become the new normal for many industries.",
    "The project deadline has been extended by two weeks.",
    "Cloud computing enables scalable and flexible infrastructure solutions.",
    "The museum's new exhibit features artwork from the Renaissance period.",
    "Electric vehicles are expected to dominate the automotive market soon.",
]

def generate_text_content(target_duration: float) -> str:
    """
    Generate text content that will result in approximately the target duration.

    Average speaking rate is about 150 words per minute, or 2.5 words per second.

    Args:
        target_duration: Target duration in seconds (5-15 seconds)

    Returns:
        Text string that will take approximately target_duration to speak
    """
    # Calculate approximate words needed
    words_per_second = 2.5
    target_words = int(target_duration * words_per_second)

    # Build text by combining sentences
    text_parts = []
    total_words = 0

    # Shuffle sentences for variety
    sentences = SAMPLE_SENTENCES.copy()
    random.shuffle(sentences)

    for sentence in sentences:
        words_in_sentence = len(sentence.split())
        if total_words + words_in_sentence > target_words:
            # Add partial sentence if we need just a few more words
            if target_words - total_words > 5:
                words_needed = target_words - total_words
                partial = ' '.join(sentence.split()[:words_needed]) + '.'
                text_parts.append(partial)
            break

        text_parts.append(sentence)
        total_words += words_in_sentence

    # If we didn't get enough content, repeat
    while total_words < target_words:
        for sentence in sentences:
            words_in_sentence = len(sentence.split())
            if total_words >= target_words:
                break
            text_parts.append(sentence)
            total_words += words_in_sentence

    return ' '.join(text_parts)


def generate_audio_with_tts(
    text: str,
    output_file: Path,
) -> float:
    """
    Generate audio file using Google Text-to-Speech.

    Args:
        text: Text to convert to speech
        output_file: Path to save audio file

    Returns:
        Actual duration of generated audio in seconds
    """
    # Generate speech using gTTS
    tts = gTTS(text=text, lang='en', slow=False)

    # Save to temporary mp3 file
    temp_mp3 = output_file.with_suffix('.mp3')
    tts.save(str(temp_mp3))

    # Convert to WAV format using ffmpeg (mono, 16kHz - standard for Whisper)
    try:
        subprocess.run([
            'ffmpeg', '-i', str(temp_mp3),
            '-ar', '16000',  # Sample rate 16kHz
            '-ac', '1',       # Mono
            '-y',             # Overwrite output
            str(output_file)
        ], check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        logger.error(f"ffmpeg conversion failed: {e.stderr.decode()}")
        raise

    # Get duration using ffprobe
    try:
        result = subprocess.run([
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            str(output_file)
        ], capture_output=True, text=True, check=True)
        duration = float(result.stdout.strip())
    except (subprocess.CalledProcessError, ValueError):
        duration = 0.0

    # Remove temporary mp3
    temp_mp3.unlink()

    return duration


def generate_test_audio_files(
    output_dir: Path,
    count: int = 20,
    min_duration: float = 5.0,
    max_duration: float = 15.0
):
    """
    Generate test audio files with real speech.

    Args:
        output_dir: Directory to save audio files
        count: Number of audio files to generate
        min_duration: Minimum duration in seconds
        max_duration: Maximum duration in seconds
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Generating {count} test audio files with real speech...")
    logger.info(f"Duration range: {min_duration}-{max_duration} seconds")
    logger.info(f"Output directory: {output_dir}")
    logger.info("Note: Using Google TTS, this may take a few minutes...")

    for i in range(count):
        # Random duration between min and max
        target_duration = random.uniform(min_duration, max_duration)

        # Generate text content for this duration
        text = generate_text_content(target_duration)

        # Generate audio file
        filename = output_dir / f"test_audio_{i:03d}.wav"

        try:
            actual_duration = generate_audio_with_tts(
                text=text,
                output_file=filename,
            )

            logger.info(
                f"Generated: {filename.name} ({actual_duration:.2f}s) - "
                f"\"{text[:50]}{'...' if len(text) > 50 else ''}\""
            )

            # Small delay to avoid rate limiting from Google TTS
            time.sleep(0.5)

        except Exception as e:
            logger.error(f"Error generating {filename.name}: {e}")
            continue

    logger.info(f"\nSuccessfully generated {count} audio files in {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate test audio files with real speech for Whisper STT testing"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("test_audio"),
        help="Output directory for audio files (default: test_audio)"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20,
        help="Number of audio files to generate (default: 20)"
    )
    parser.add_argument(
        "--min-duration",
        type=float,
        default=5.0,
        help="Minimum duration in seconds (default: 5.0)"
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=15.0,
        help="Maximum duration in seconds (default: 15.0)"
    )

    args = parser.parse_args()

    # Set random seed for reproducibility
    random.seed(42)

    generate_test_audio_files(
        output_dir=args.output,
        count=args.count,
        min_duration=args.min_duration,
        max_duration=args.max_duration
    )


if __name__ == "__main__":
    main()
