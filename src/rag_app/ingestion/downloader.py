import os
import re
import time

import whisper
import yt_dlp
from deep_translator import GoogleTranslator
from youtube_transcript_api import YouTubeTranscriptApi

# ================ CONFIGURATION ================
from rag_app.core.config import (
    PLAYLIST_URL,
    START_FROM_VIDEO,
    TRANSCRIPTS_DIR,
    WHISPER_MODEL,
)

OUTPUT_DIR = TRANSCRIPTS_DIR
# ===============================================

api = YouTubeTranscriptApi()
translator = GoogleTranslator(source="auto", target="en")
whisper_model = None


def safe_filename(title, index):
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title)
    title = title.strip(" .")[:140]
    return f"{index:03d}_{title or 'video'}.txt"


def save_transcript(index, title, video_id, text, method):
    filepath = os.path.join(OUTPUT_DIR, safe_filename(title, index))

    with open(filepath, "w", encoding="utf-8") as file:
        file.write(f"Title: {title}\n")
        file.write(f"URL: https://www.youtube.com/watch?v={video_id}\n")
        file.write(f"Transcript method: {method}\n")
        file.write("=" * 60 + "\n\n")
        file.write(text)

    print(f"Saved: {filepath}")


def fetch_captions(video_id, languages):
    transcript = api.fetch(video_id, languages=languages)
    return " ".join(
        segment.text.replace("\n", " ").strip()
        for segment in transcript
    )


def download_audio(video_id, index):
    audio_dir = os.path.abspath(os.path.join(OUTPUT_DIR, "_audio"))
    os.makedirs(audio_dir, exist_ok=True)

    output_template = os.path.join(
        audio_dir, f"{index:03d}_{video_id}.%(ext)s"
    )

    options = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(
            f"https://www.youtube.com/watch?v={video_id}",
            download=True,
        )
        audio_path = ydl.prepare_filename(info)

    if not os.path.exists(audio_path):
        base = os.path.splitext(audio_path)[0]
        candidates = [
            base + ".m4a",
            base + ".webm",
            base + ".opus",
            base + ".mp3",
        ]
        audio_path = next(
            (p for p in candidates if os.path.exists(p)),
            audio_path,
        )

    if not os.path.exists(audio_path):
        raise FileNotFoundError("Downloaded audio file not found.")

    return audio_path


def transcribe_audio(video_id, index):
    global whisper_model

    audio_path = download_audio(video_id, index)

    if whisper_model is None:
        print("Loading Whisper model...")
        whisper_model = whisper.load_model(WHISPER_MODEL)

    result = whisper_model.transcribe(
        audio_path,
        task="transcribe",
        fp16=False,
    )

    text = result.get("text", "").strip()
    if not text:
        raise ValueError("Whisper returned an empty transcript.")

    language = result.get("language", "unknown")
    return text, f"Whisper transcription ({language})"


def translate_hindi_captions(video_id):
    hindi_text = fetch_captions(video_id, ["hi"])

    if not hindi_text.strip():
        raise ValueError("Hindi captions are empty.")

    words = hindi_text.split()
    translated_chunks = []
    chunk = []

    for word in words:
        chunk.append(word)

        if len(" ".join(chunk)) >= 3000:
            translated_chunks.append(translator.translate(" ".join(chunk)))
            chunk = []
            time.sleep(0.3)

    if chunk:
        translated_chunks.append(translator.translate(" ".join(chunk)))

    return " ".join(translated_chunks)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ================ LOAD PLAYLIST ================
    try:
        with yt_dlp.YoutubeDL({
            "extract_flat": True,
            "quiet": True,
            "ignoreerrors": True,
        }) as ydl:
            playlist = ydl.extract_info(PLAYLIST_URL, download=False)

        if not playlist:
            raise ValueError("Could not load playlist.")

        videos = playlist.get("entries") or []

    except Exception as error:
        print(f"Could not load playlist: {error}")
        raise SystemExit(1)

    # ================ PROCESS VIDEOS ================
    successful = 0
    failed = []

    if START_FROM_VIDEO < 1:
        raise ValueError("START_FROM must be at least 1.")

    for index, video in enumerate(videos, start=1):
        if index < START_FROM_VIDEO:
            print(f"[{index}/{len(videos)}] Skipping video.")
            continue

        if not video:
            continue

        video_id = video.get("id")
        title = video.get("title") or f"video_{index}"

        if not video_id:
            failed.append((title, "Missing video ID"))
            continue

        print(f"\n[{index}/{len(videos)}] {title}")

        # Method 1: Existing English captions
        try:
            text = fetch_captions(video_id, ["en", "en-US", "en-GB"])

            if text.strip():
                save_transcript(
                    index, title, video_id, text,
                    "English YouTube captions",
                )
                successful += 1
                continue

        except Exception as error:
            print(f"English captions unavailable: {type(error).__name__}")

        # Method 2: Audio transcription with Whisper
        try:
            text, method = transcribe_audio(video_id, index)

            save_transcript(index, title, video_id, text, method)
            successful += 1
            continue

        except Exception as error:
            print(f"Whisper transcription failed: {error}")

        # Method 3: Translate Hindi captions into English
        try:
            text = translate_hindi_captions(video_id)

            save_transcript(
                index, title, video_id, text,
                "English translation of Hindi captions",
            )
            successful += 1
            continue

        except Exception as error:
            print(f"Hindi caption translation failed: {error}")
            failed.append((title, str(error)))

    # ================ SUMMARY ================
    print("\n" + "=" * 55)
    print("EXTRACTION COMPLETED")
    print(f"Videos in playlist: {len(videos)}")
    print(f"Starting from video: {START_FROM_VIDEO}")
    print(f"Successful transcripts: {successful}")
    print(f"Failed videos: {len(failed)}")
    print(f"Output folder: {os.path.abspath(OUTPUT_DIR)}")

    if failed:
        print("\nVideos still needing attention:")
        for title, reason in failed:
            print(f"- {title}: {reason}")


if __name__ == "__main__":
    main()