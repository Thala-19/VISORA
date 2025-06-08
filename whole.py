import os
import av
import streamlit as st
import speechbrain as sb
from audiorecorder import audiorecorder
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
# from speechbrain.inference import EncoderDecoderASR
import whisper
import tempfile
# import subprocess
from tts_model import synthesize_speech
from gemini_module import gemini_get_response

def check_camera_error():
    if os.path.exists("camera_error.txt"):
        with open("camera_error.txt") as f:
            return f.read()
    return None

def contains_what_am_i_seeing(text):
    return "What am I seeing?" in text

st.title('VISORA')

# Global ASR model placeholder
# asr_model = None

# # Function to load the ASR model lazily
# def load_asr_model():
#     global asr_model
#     if asr_model is None:
#         asr_model = EncoderDecoderASR.from_hparams(
#             source="speechbrain/asr-conformer-transformerlm-librispeech",
#             savedir="pretrained_models/asr-transformer-transformerlm-librispeech"
#         )
#     return asr_model

# # Speech to text function uses already loaded model
# def SpeechToText():
#     model = load_asr_model()
#     text = model.transcribe_file("inputAudio.wav")
#     return text


# --- Audio Recorder UI ---
audio = audiorecorder("🎤 Record Your Voice")

if len(audio) > 0:
    # st.audio(audio.export().read())
    # audio.export("inputAudio.wav", format="wav")
    # transcript = SpeechToText()
    # st.markdown("**Transcription:**")
    # st.markdown(transcript)
    # with open("transcript.txt", "w", encoding="utf-8") as file:
    #     file.write(transcript)
    st.audio(audio.export().read(), format="audio/wav")

    # Simpan audio ke file temporer
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        audio.export(tmp.name, format="wav")
        temp_audio_path = tmp.name

    # Transkripsi dengan Whisper
    with st.spinner("Transcribing with Whisper..."):
        model = whisper.load_model("medium")  # bisa ganti ke "base", "medium", "large"
        result = model.transcribe(temp_audio_path)

    st.markdown("**Transcribed Text:**")
    st.markdown(result["text"])
    with open("transcript.txt", "w", encoding="utf-8") as file:
        file.write(result["text"] + "Make your response less than 60 words\n\n")
    # st.text_area("Result", result["text"], height=300)

    if contains_what_am_i_seeing(result["text"]):
        with open("output.txt", "r") as file:
            text = file.read().strip()  # Read and remove any extra spaces/newlines
        with st.spinner("Generating speech..."):
            audio_bytes = synthesize_speech(text)
        st.success("Done!")
        # st.audio(audio_path, format="audio/wav")
        st.audio(audio_bytes)
    else:
        response = gemini_get_response()
        st.markdown(response)
        response_audio = synthesize_speech(response)
        st.audio(response_audio)
            

# Load class names
if not os.path.exists("objects.txt"):
    st.error("⚠️ ERROR: File 'objects.txt' tidak ditemukan!")
    st.stop()

with open("objects.txt", "r") as f:
    classNames = f.read().splitlines()

# Load model
weightsPath = "frozen_inference_graph.pb"
configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"

if not os.path.exists(weightsPath) or not os.path.exists(configPath):
    st.error("⚠️ ERROR: Model tidak ditemukan!")
    st.stop()

net = cv2.dnn_DetectionModel(weightsPath, configPath)
net.setInputSize(320, 320)
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

Colors = np.random.uniform(0, 255, size=(len(classNames), 3))

# Detected objects (store across sessions)
if "detected_objects" not in st.session_state:
    st.session_state.detected_objects = set()

class VideoTransformer(VideoTransformerBase):
    def __init__(self):
        self.detected_objects = set()
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")

        classIds, confs, bbox = net.detect(img, confThreshold=0.5)
        if len(classIds) != 0:
            bbox = list(bbox)
            confs = list(map(float, np.array(confs).reshape(-1)))
            indices = cv2.dnn.NMSBoxes(bbox, confs, 0.5, 0.2)

            new_labels = set()

            for i in indices.flatten():
                x, y, w, h = bbox[i]
                label = classNames[classIds[i] - 1]
                conf = str(round(confs[i], 2))
                color = Colors[classIds[i] - 1]

                cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
                cv2.putText(img, f"{label} {conf}", (x + 10, y + 20), cv2.FONT_HERSHEY_PLAIN, 1, color, 2)

                new_labels.add(label)
                # st.session_state.detected_objects = self.detected_objects
                # print(f"[DEBUG] st.session_state.detected_objects updated: {st.session_state.detected_objects}")

            if not new_labels.issubset(self.detected_objects):
                self.detected_objects.update(new_labels)
                # Save to file here
                objects = list(self.detected_objects)
                with open("output.txt", "w", encoding="utf-8") as f:
                    f.write("You are currently seeing\n")
                    for i, obj in enumerate(objects):
                        f.write(obj)
                        if i != len(objects) - 1:
                            f.write("\nthen\n")
        return img
    
    

# Streamlit UI
st.title("📷 Kamera Deteksi Objek (HP/Remote Camera Ready)")

start = st.button("📷 Open Camera")
stop = st.button("🛑 Stop Camera")

if start:
    st.session_state["camera_active"] = True

if stop:
    st.session_state["camera_active"] = False

if st.session_state.get("camera_active", False):
    ctx = webrtc_streamer(key="example", video_processor_factory=VideoTransformer)
    st.info("📡 Kamera aktif - deteksi sedang berjalan...")

    if ctx.video_transformer:
        detected = ctx.video_transformer.detected_objects
        if detected:
            st.write("Deteksi objek saat ini:", list(detected))
