#!/usr/bin/env python3
"""
AI RemixMate CLI with Bridge Integration

This module provides the main CLI interface for AI RemixMate including:
- remixmate add song.mp3 --name "Artist - Title"
- remixmate bridge --base "SongA" --match "SongB" --out-dir runs/session1
- remixmate recommend --base "SongA" --top 5 --filter key_compatible
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import librosa

from scripts.core.features import extract_features_from_wav
from scripts.core.musical_analysis import MusicalAnalyzer
from scripts.core.paths import other_path, vocals_path
from scripts.core.python_bridge import PythonBridge
from scripts.core.real_optimizer import RealOptimizer


def generate_stems_and_params(base_song: str, match_song: str, out_dir: str) -> Dict[str, Any]:
    """
    Generate stems and suggested mix parameters for bridge integration.

    Args:
        base_song: Base song name (vocals source)
        match_song: Match song name (instrumentals source)
        out_dir: Output directory

    Returns:
        Dictionary with stem paths and parameters
    """
    print(f"🎵 Generating stems and parameters for: {base_song} + {match_song}")

    # Get file paths
    vocals_file = vocals_path(base_song)
    instrumentals_file = other_path(match_song)

    if not vocals_file.exists() or not instrumentals_file.exists():
        raise FileNotFoundError("Required audio files not found")

    # Load audio
    vocals, sr = librosa.load(str(vocals_file), sr=44100, mono=True)
    instrumentals, sr = librosa.load(str(instrumentals_file), sr=44100, mono=True)

    # Analyze musical compatibility
    musical_analyzer = MusicalAnalyzer()
    vocals_corrected, instrumentals_corrected, correction_info = musical_analyzer.apply_musical_corrections(
        vocals, instrumentals
    )

    # Optimize parameters
    optimizer = RealOptimizer()
    optimization_result = optimizer.optimize(vocals_corrected, instrumentals_corrected, max_iterations=50)

    # Extract features for BPM/key detection
    base_features = extract_features_from_wav(vocals_file)
    match_features = extract_features_from_wav(instrumentals_file)

    # Create output directory
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save processed stems
    vocals_output = out_path / "vocals.wav"
    instrumentals_output = out_path / "instrumental.wav"

    import soundfile as sf
    sf.write(str(vocals_output), vocals_corrected, sr)
    sf.write(str(instrumentals_output), instrumentals_corrected, sr)

    # Build stems dictionary
    stems = {
        "vocals_path": str(vocals_output),
        "instrumental_path": str(instrumentals_output),
        "vocals_bpm": base_features.tempo,
        "instrumental_bpm": match_features.tempo,
        "vocals_key": "8A",  # Default, would be detected from features
        "instrumental_key": "8A",  # Default, would be detected from features
        "project_bpm": (base_features.tempo + match_features.tempo) / 2,
        "mix_params": {
            "vocal_gain_db": optimization_result.best_parameters.vocal_gain,
            "inst_gain_db": optimization_result.best_parameters.instrumental_gain,
            "sidechain_amount": optimization_result.best_parameters.sidechain_amount,
            "hp_filter_hz": optimization_result.best_parameters.eq_low_cut_freq,
            "reverb_send": optimization_result.best_parameters.reverb_send
        }
    }

    return stems


def cmd_bridge(args) -> int:
    """Bridge command: Create remix using Python-only processing."""
    print("🐍 AI RemixMate Bridge - Python-Only Processing")
    print("=" * 60)

    try:
        # Create Python bridge
        bridge = PythonBridge()

        # Create remix
        result = bridge.create_remix(
            base_song=args.base,
            match_song=args.match,
            output_dir=args.out_dir,
            preset=args.preset,
            optimize=args.optimize,
            online=args.online
        )

        if result["success"]:
            print("\n✅ Python bridge completed successfully!")
            print(f"   Session ID: {result['session_id']}")
            print(f"   Processing time: {result['processing_time']:.2f}s")
            print(f"   Mix output: {result['files']['mix_output']}")

            # Print quality metrics
            if "quality_metrics" in result:
                print("\n📊 Quality Metrics:")
                def shown(value) -> str:
                    if value is None:
                        return "not available"
                    return f"{value:.2f}" if isinstance(value, (int, float)) else str(value)

                for metric, value in result["quality_metrics"].items():
                    if isinstance(value, dict):
                        print(f"   {metric}:")
                        for sub_metric, sub_value in value.items():
                            print(f"     {sub_metric}: {shown(sub_value)}")
                    else:
                        print(f"   {metric}: {shown(value)}")

            return 0
        else:
            print(f"❌ Python bridge failed: {result.get('error', 'Unknown error')}")
            return 1

    except Exception as e:
        print(f"❌ Bridge command failed: {e}")
        return 1


def cmd_recommend(args) -> int:
    """Recommend command: Find compatible songs for remixing."""
    from scripts.core.audio_source import has_source_audio
    from scripts.core.paths import LIBRARY_DIR, song_dir
    from scripts.core.recommend import get_recommendations

    if not has_source_audio(args.base):
        print(f"❌ '{args.base}' is not in the library")
        print(f"   Add it with: remixmate add path/to/song.mp3 --name '{args.base}'")
        return 1

    songs = get_recommendations(song_dir(args.base), LIBRARY_DIR, limit=sys.maxsize)
    if args.filter == 'key_compatible':      # 0.5 and below is a clash (docs/DJ_THEORY.md, section 2)
        songs = [s for s in songs if (s["harmonic_score"] or 0.0) > 0.5]
    elif args.filter == 'tempo_compatible':  # within 10 percent, also at half or double speed
        songs = [s for s in songs if s["bpm_score"] > 0.0]

    if not songs:
        print(f"No compatible song found for '{args.base}'. Add more songs with: remixmate add FILE")
        return 0
    print(f"🎵 Songs that go with '{args.base}', best first:")
    for i, song in enumerate(songs[:args.top], 1):
        print(f"{i:2d}. {song['name']:<40} score {song['overall']:.2f} | {song['bpm']:5.1f} BPM | "
              f"key {song['camelot'] or 'not analysed'}")
    return 0


def cmd_add(args) -> int:
    """Add command: put a local audio file in the library."""
    from scripts.core.local_ingest import add_song

    print(f"Adding {args.file}." + (" Splitting it takes a few minutes." if args.split else ""), flush=True)
    song, problems = add_song(args.file, name=args.name, split=args.split)
    if problems:
        print(f"'{song}' is in the library, but {', and '.join(problems)}")
        return 1
    print(f"'{song}' is in the library and ready to mix.")
    print("Its licence is stored as unknown: check your rights before you share a mix made from it.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the main argument parser."""
    parser = argparse.ArgumentParser(
        description="AI RemixMate - Professional Remix Generator with Python-Only Processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Put one of your own audio files in the library
  python scripts/remixmate_cli.py add song.mp3 --name "Artist - Title"

  # Create remix using Python-only processing
  python scripts/remixmate_cli.py bridge --base "SongA" --match "SongB" --out-dir runs/session1

  # Create club-style remix with optimization
  python scripts/remixmate_cli.py bridge --base "SongA" --match "SongB" --out-dir runs/session1 --preset club --optimize

  # Find key-compatible songs
  python scripts/remixmate_cli.py recommend --base "SongA" --top 5 --filter key_compatible

  # Find similar songs
  python scripts/remixmate_cli.py recommend --base "SongA" --top 10 --filter similarity
        """
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Add command
    add_parser = subparsers.add_parser('add', help='Put one of your own audio files in the library')
    add_parser.add_argument('file', type=Path, metavar='FILE', help='Audio file, for example an MP3 or WAV')
    add_parser.add_argument('--name', help='Name in the library (default: the file name)')
    add_parser.add_argument('--split', action='store_true',
                            help='Also split the song into voice, drums, bass and the rest with Demucs')
    add_parser.set_defaults(func=cmd_add)

    # Bridge command
    bridge_parser = subparsers.add_parser('bridge', help='Create remix using Python-only processing')
    bridge_parser.add_argument('--base', required=True, help='Base song name (vocals source)')
    bridge_parser.add_argument('--match', required=True, help='Match song name (instrumentals source)')
    bridge_parser.add_argument('--out-dir', required=True, help='Output directory for session')
    bridge_parser.add_argument('--preset', choices=['radio', 'club', 'ambient'], default='radio', help='Remix preset style')
    bridge_parser.add_argument('--optimize', action='store_true', help='Use iterative optimization')
    bridge_parser.add_argument('--online', action='store_true', help='No effect: add missing songs with python -m scripts.download first')
    bridge_parser.set_defaults(func=cmd_bridge)

    # Recommend command
    recommend_parser = subparsers.add_parser('recommend', help='Recommend compatible songs')
    recommend_parser.add_argument('--base', required=True, help='Base song name')
    recommend_parser.add_argument('--top', type=int, default=5, help='Number of recommendations')
    recommend_parser.add_argument('--filter',
                                choices=['similarity', 'key_compatible', 'tempo_compatible'],
                                default='similarity', help='Filtering method')
    recommend_parser.set_defaults(func=cmd_recommend)

    return parser


def main() -> int:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return 1

    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\n⚠️ Operation cancelled by user")
        return 1
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
