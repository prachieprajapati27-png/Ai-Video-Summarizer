import whisper

print("Loading Whisper model...")

model = whisper.load_model("base")

print("Transcribing audio...")

result = model.transcribe(
    "sample.wav",
    language="en",
    fp16=False
)

transcript = result["text"]

print("\nTRANSCRIPTION:\n")
print(transcript)

with open("transcript.txt", "w", encoding="utf-8") as file:
    file.write(transcript)

print("\nTranscript saved successfully!")