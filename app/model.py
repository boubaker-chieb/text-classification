from transformers import pipeline

class TextClassifier:   
    def __init__(self):
        self.classifier = pipeline(
            "text-classification",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )

    def predict(self, text: str):
        result = self.classifier(text)[0]
        return {
            "label": result["label"],
            "confidence": round(result["score"], 4)
        }