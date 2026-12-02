
import numpy as np
import torch
import librosa

from transformers import AutoModel, Wav2Vec2FeatureExtractor


MODEL_NAME = "m-a-p/MERT-v1-95M"
TARGET_SR = 24000


class MERTFeatureExtractor:

    def __init__(self, model_name=MODEL_NAME, device=None):

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device

        print(f"Loading MERT on {self.device}...")

        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        self.model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        self.model.to(self.device)
        self.model.eval()

        self.target_sr = self.processor.sampling_rate

    def extract_features(self, y, sr, layer=12):

        """
        Extract MERT representations from one mono audio window.

        layer:
            1 to 12 = Transformer layers
            0 = initial representation
        """

        y = np.asarray(y, dtype=np.float32)

        if y.ndim != 1:
            raise ValueError("MERT input must be mono.")

        # Resample to the sampling rate expected by MERT.
        if sr != self.target_sr:
            y = librosa.resample(
                y,
                orig_sr=sr,
                target_sr=self.target_sr
            )

        # Prepare audio using the official feature extractor.
        inputs = self.processor(
            y,
            sampling_rate=self.target_sr,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Inference only: no gradient computation.
        with torch.no_grad():

            outputs = self.model(
                **inputs,
                output_hidden_states=True
            )

        # Hidden states:
        # hidden_states[0] = initial representation
        # hidden_states[1] = Transformer layer 1
        # ...
        # hidden_states[12] = Transformer layer 12

        if layer < 0 or layer >= len(outputs.hidden_states):
            raise ValueError("Invalid MERT layer.")

        representation = outputs.hidden_states[layer]

        # Shape: (batch, time, 768)
        representation = representation.squeeze(0)

        # Temporal aggregation.
        representation = representation.cpu().numpy()

        features = {}

        mean_features = np.mean(representation, axis=0)
        std_features = np.std(representation, axis=0)

        for i in range(len(mean_features)):

            features[f"mert_mean_{i}"] = mean_features[i]
            features[f"mert_std_{i}"] = std_features[i]

        return features
