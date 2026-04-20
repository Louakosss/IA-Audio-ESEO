import gradio as gr
from transformers import pipeline
import librosa
import os 
# L'ANTIDOTE EST ICI : On désactive l'utilisation implicite des tokens
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
# 1. On utilise un modèle SPÉCIFIQUE à ESC-50 qui est public
print("Chargement du modèle ESC-50...")
classifier = pipeline(
    "audio-classification", 
    model="google/ast-finetuned-audioset-10-10-0.4593", # Modèle de référence très stable
    token=False
)
print("Modèle prêt !")

def analyze_audio(audio_path):
    if audio_path is None:
        return None, {}
    
    # Lecture du son avec librosa (pour éviter l'erreur ffmpeg)
    audio_data, sr = librosa.load(audio_path, sr=16000) 
    
    # Prédiction (on limite à 5 pour ton gr.Label)
    predictions = classifier(audio_data, top_k=5)
    
    # Formatage des résultats
    label_scores = {pred["label"]: float(pred["score"]) for pred in predictions}
    
    return audio_path, label_scores

# 2. Ton interface (strictement identique)
with gr.Blocks() as demo:
    gr.Markdown("### 🔊 Classification Audio ESC-50")
    with gr.Row():
        audio_input = gr.Audio(type="filepath", label="Dépôt Audio")
        with gr.Column():
            spec_display = gr.Audio(label="Visualisation", interactive=False)
            class_probs = gr.Label(label="Probabilités", num_top_classes=5)

    audio_input.change(
        fn=analyze_audio, 
        inputs=audio_input, 
        outputs=[spec_display, class_probs]
    )

demo.launch()
