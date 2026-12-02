import subprocess

video_path = "sample.mp4"
audio_path = "extracted_audio.wav"

command = [
    "ffmpeg",
    "-i", video_path,
    "-vn",
    "-acodec", "pcm_s16le",
    "-ar", "16000",
    "-ac", "1",
    audio_path
]

subprocess.run(command, check=True)

print("Audio extracted successfully!")