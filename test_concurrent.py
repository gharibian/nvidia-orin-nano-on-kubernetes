#!/usr/bin/env python3
"""
Test script for concurrent requests.
"""
import asyncio
import aiohttp
import time
import os
from pathlib import Path

TEST_AUDIO = "test_audio/test_audio_000.wav"
BASE_URL = "http://orin:30850"
NUM_CONCURRENT = 8

async def transcribe_audio(session, audio_path, request_id):
    """Send a transcription request."""
    start_time = time.time()

    with open(audio_path, 'rb') as f:
        data = aiohttp.FormData()
        data.add_field('audio', f, filename=os.path.basename(audio_path))

        try:
            async with session.post(f"{BASE_URL}/transcribe", data=data) as response:
                result = await response.json()
                elapsed = time.time() - start_time

                print(f"Request {request_id}: {elapsed:.2f}s - Text: {result['text'][:50]}...")
                return {
                    'request_id': request_id,
                    'elapsed': elapsed,
                    'processing_time': result.get('processing_time', 0),
                    'text': result['text']
                }
        except Exception as e:
            elapsed = time.time() - start_time
            print(f"Request {request_id} FAILED after {elapsed:.2f}s: {e}")
            return None

async def main():
    print(f"Testing concurrent transcription with {NUM_CONCURRENT} requests")
    print(f"Audio file: {TEST_AUDIO}")
    print("-" * 60)

    # Check if audio file exists
    if not os.path.exists(TEST_AUDIO):
        print(f"Error: Audio file not found: {TEST_AUDIO}")
        return

    # Wait for service to be ready
    print("Waiting for service to be ready...")
    await asyncio.sleep(2)

    # Send concurrent requests
    start_time = time.time()

    async with aiohttp.ClientSession() as session:
        tasks = [
            transcribe_audio(session, TEST_AUDIO, i)
            for i in range(NUM_CONCURRENT)
        ]
        results = await asyncio.gather(*tasks)

    total_time = time.time() - start_time

    # Analyze results
    print("-" * 60)
    successful = [r for r in results if r is not None]
    failed = len(results) - len(successful)

    print(f"\nResults:")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Successful: {len(successful)}/{NUM_CONCURRENT}")
    print(f"  Failed: {failed}")

    if successful:
        avg_elapsed = sum(r['elapsed'] for r in successful) / len(successful)
        min_elapsed = min(r['elapsed'] for r in successful)
        max_elapsed = max(r['elapsed'] for r in successful)

        print(f"\nResponse times:")
        print(f"  Average: {avg_elapsed:.2f}s")
        print(f"  Min: {min_elapsed:.2f}s")
        print(f"  Max: {max_elapsed:.2f}s")

if __name__ == "__main__":
    asyncio.run(main())
