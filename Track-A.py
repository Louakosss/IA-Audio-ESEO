
import gradio as gr
from transformers import pipeline
import librosa



print("Chargement du modèle ESC-50...")
classifier = pipeline(
    "audio-classification", 
    model="MIT/ast-finetuned-esc50",
    token = "hf_ZcCAftwDkPhiGfbNuDTgEwqZZxDDnpesd"
   
)
def predict(audio):
    
    speech, sr = librosa.load(audio, sr=16000)
    
    
    preds = classifier(speech)
    
    
    outputs = {p["label"]: float(p["score"]) for p in preds}
    return outputs


demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label="Fichier Audio"),
    outputs=gr.Label(num_top_classes=5, label="Prédictions"),
    title="Classification Audio ESC-50",
    description="Interface Gradio pour le module IAPP1."
)

if __name__ == "__main__":
    demo.launch()

