import streamlit as st
import subprocess
import whisper
from transformers import pipeline

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Video Summarizer",
    page_icon="🎬",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #101827, #17243b);
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 800;
    padding: 15px;
}
.subtitle {
    text-align: center;
    color: #b9c6dc !important;
    font-size: 17px;
    margin-bottom: 30px;
}
.panel {
    background: #202f46;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #354967;
    margin-bottom: 15px;
}
.stButton > button {
    background: #6558e8;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}
.stButton > button:hover {
    background: #8175ff;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🎬 AI VIDEO SUMMARIZER</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Transform long videos into clear, '
    'meaningful summaries using Artificial Intelligence.</div>',
    unsafe_allow_html=True
)

st.divider()

# ---------------- UPLOAD ----------------

st.markdown("### 📤 Upload Your Video")

uploaded_file = st.file_uploader(
    "Choose an MP4 video",
    type=["mp4"]
)

if uploaded_file is not None:

    with open("uploaded_video.mp4", "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("Video uploaded successfully!")

    st.video("uploaded_video.mp4")

    if st.button("✨ Generate AI Summary", use_container_width=True):

        try:
            with st.spinner("🎵 Extracting audio..."):

                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-i", "uploaded_video.mp4",
                        "-vn", "-ac", "1",
                        "-ar", "16000",
                        "-c:a", "pcm_s16le",
                        "sample.wav"
                    ],
                    check=True,
                    capture_output=True
                )

            with st.spinner("📝 Transcribing video using Whisper..."):

                whisper_model = whisper.load_model("base")

                result = whisper_model.transcribe(
                    "sample.wav",
                    language="en",
                    fp16=False
                )

                transcript = result["text"]

            with st.spinner("🤖 Generating AI summary..."):

                summarizer = pipeline(
                    "summarization",
                    model="sshleifer/distilbart-cnn-12-6"
                )

                words = transcript.split()

                chunks = [
                    " ".join(words[i:i + 400])
                    for i in range(0, len(words), 400)
                ]

                summaries = []

                for chunk in chunks:
                    result = summarizer(
                        chunk,
                        max_length=100,
                        min_length=25,
                        do_sample=False,
                        truncation=True
                    )

                    summaries.append(result[0]["summary_text"])

                final_summary = " ".join(summaries)

            st.success("🎉 Summary generated successfully!")

            # ---------------- RESULTS ----------------

            st.divider()
            st.markdown("## 📊 Your Results")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### 📝 Video Transcript")
                with st.container(border=True):
                    st.write(transcript)

                st.download_button(
                    "📥 Download Transcript",
                    data=transcript,
                    file_name="transcript.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            with col2:
                st.markdown("### ✨ AI Generated Summary")
                with st.container(border=True):
                    st.write(final_summary)

                st.download_button(
                    "📥 Download Summary",
                    data=final_summary,
                    file_name="summary.txt",
                    mime="text/plain",
                    use_container_width=True
                )

        except subprocess.CalledProcessError as error:
            st.error("Audio extraction failed. Check that your video contains audio.")
            st.code(error.stderr.decode("utf-8", errors="replace"))

        except Exception as error:
            st.error(f"Something went wrong: {error}")

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<p style='text-align:center;color:#9aabc3;'>"
    "Built with Python | Whisper | DistilBART | Streamlit"
    "</p>",
    unsafe_allow_html=True
)