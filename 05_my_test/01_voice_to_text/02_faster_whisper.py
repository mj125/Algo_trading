from faster_whisper import WhisperModel
from pathlib import Path

# Load model
model = WhisperModel(
    "medium",
    device="cpu",
    compute_type="int8"
)

audio_folder = Path("data/")
output_folder = Path("text_file")

output_folder.mkdir(exist_ok=True)

# Find all MP3 files
audio_files = list(audio_folder.glob("*.mp3"))

print(f"Found {len(audio_files)} audio files")

for audio_file in audio_files:

    print(f"Processing: {audio_file.name}")

    segments, info = model.transcribe(
        str(audio_file),
        language="fa",
        beam_size=5
    )

    text = []

    for segment in segments:
        text.append(segment.text)

    # Save transcript
    output_file = output_folder / f"{audio_file.stem}.txt"

    with open(output_file, "w", encoding="utf-8") as f:
        f.write(" ".join(text))

    print(f"Saved: {output_file}")

print("All files processed!")