from transformers import pipeline
from transformers import AutoTokenizer

MODEL = "sshleifer/distilbart-cnn-12-6"

print("Loading summarization model...")

summarizer = pipeline(
    "summarization",
    model=MODEL
)

tokenizer = AutoTokenizer.from_pretrained(MODEL)

print("Model loaded successfully!")

# Read transcript
with open("transcript.txt", "r", encoding="utf-8") as file:
    text = file.read()

# Split transcript into chunks
words = text.split()
chunk_size = 400

chunks = [
    " ".join(words[i:i + chunk_size])
    for i in range(0, len(words), chunk_size)
]

print(f"Total chunks: {len(chunks)}")

# Summarize each chunk
summaries = []

for i, chunk in enumerate(chunks):
    print(f"Summarizing chunk {i + 1}...")

    result = summarizer(
        chunk,
        max_length=100,
        min_length=25,
        do_sample=False,
        truncation=True
    )

    summaries.append(result[0]["summary_text"])

# Combine summaries
final_text = " ".join(summaries)

# Save final summary
with open("summary.txt", "w", encoding="utf-8") as file:
    file.write(final_text)

print("\nFINAL SUMMARY:\n")
print(final_text)

print("\nSummary saved successfully!")