import base64
import os
import whisper
import librosa
import numpy as np
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

app = FastAPI()

# Load the AI model (This is the expert for Tamil, Telugu, etc.)
model = whisper.load_model("base")

# This is the "Shape" of the data the tester will send you
class EvaluationRequest(BaseModel):
    language: str
    audio_format: str
    audio_base64_format: str 

@app.post("/evaluate") # This makes your URL: https://.../evaluate
async def process_audio(request: EvaluationRequest, x_api_key: str = Header(None)):
    
    # 1. Security Check: The "Secret Handshake"
    if x_api_key != "MY_TEST_KEY_123":
        raise HTTPException(status_code=401, detail="Wrong API Key!")

    try:
        # 2. Turn the Base64 text back into a Sound File
        audio_bytes = base64.b64decode(request.audio_base_64_format)
        with open("test.mp3", "wb") as f:
            f.write(audio_bytes)

        # 3. Detect Language (The AI listens to the first few seconds)
        audio = whisper.load_audio("test.mp3")
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio).to(model.device)
        _, probs = model.detect_language(mel)
        lang_code = max(probs, key=probs.get) # e.g. 'ta' for Tamil

        # 4. Detect Real vs Fake (Simple Sound Check)
        y, sr = librosa.load("test.mp3")
        flatness = np.mean(librosa.feature.spectral_flatness(y=y))
        classification = "FAKE" if flatness < 0.01 else "REAL"

        # 5. Send the Answer Back
        return {
            "language": lang_code, # You can map 'ta' to 'Tamil' later
            "classification": classification,
            "confidence_score": round(float(probs[lang_code]), 2)
        }
    finally:
        if os.path.exists("test.mp3"): os.remove("test.mp3")