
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
        self.model.config.output_hidden_states = True

        self.target_sr = self.processor.sampling_rate

    def extract_features(self, y, sr, layer=12):

        y = np.asarray(y, dtype=np.float32)

        if y.ndim != 1:
            raise ValueError("MERT input must be mono.")

        if len(y) == 0:
            raise ValueError("Audio window is empty.")

        if sr != self.target_sr:
            y = librosa.resample(
                y,
                orig_sr=sr,
                target_sr=self.target_sr
            )

        inputs = self.processor(
            y,
            sampling_rate=self.target_sr,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(
                **inputs,
                output_hidden_states=True,
                return_dict=True
            )

        hidden_states = getattr(outputs, "hidden_states", None)

        if hidden_states is not None:

            if layer < 0 or layer >= len(hidden_states):
                raise ValueError(
                    f"Invalid layer {layer}. "
                    f"Available layers: {len(hidden_states)}"
                )

            representation = hidden_states[layer]

        else:

            last_hidden_state = getattr(
                outputs, "last_hidden_state", None
            )

            if last_hidden_state is None:
                raise RuntimeError(
                    "MERT returned neither hidden_states "
                    "nor last_hidden_state."
                )

            if layer != 12:
                raise RuntimeError(
                    "Intermediate hidden states are unavailable."
                )

            representation = last_hidden_state

        representation = representation.squeeze(0)
        representation = representation.cpu().numpy()

        mean_features = np.mean(representation, axis=0)
        std_features = np.std(representation, axis=0)

        features = {}

        for i in range(len(mean_features)):
            features[f"mert_mean_{i}"] = mean_features[i]
            features[f"mert_std_{i}"] = std_features[i]

        return features




    def extract_all_layers(self, y, sr):
        """
        Extract mean and standard deviation features
        from all 12 Transformer layers of MERT.
        """

        y = np.asarray(y, dtype=np.float32)

        if y.ndim != 1:
            raise ValueError("MERT input must be mono.")

        if len(y) == 0:
            raise ValueError("Audio window is empty.")

        if sr != self.target_sr:
            y = librosa.resample(
                y,
                orig_sr=sr,
                target_sr=self.target_sr
            )

        inputs = self.processor(
            y,
            sampling_rate=self.target_sr,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        # Store the output of each Transformer layer
        layer_outputs = {}

        transformer_layers = self.model.encoder.layers

        def make_hook(layer_id):

            def hook(module, inputs, output):

                hidden = output[0] if isinstance(output, tuple) else output

                layer_outputs[layer_id] = (
                    hidden.detach().squeeze(0).cpu()
                )

            return hook

        # Register one hook per Transformer layer
        hooks = []

        for layer_id, layer_module in enumerate(
            transformer_layers, start=1
        ):
            hooks.append(
                layer_module.register_forward_hook(
                    make_hook(layer_id)
                )
            )

        try:
            # One forward pass through the complete model
            with torch.no_grad():
                self.model(
                    **inputs,
                    output_hidden_states=False,
                    return_dict=True
                )

        finally:
            # Always remove hooks after inference
            for hook_handle in hooks:
                hook_handle.remove()

        if len(layer_outputs) != len(transformer_layers):
            raise RuntimeError(
                f"Expected {len(transformer_layers)} layers, "
                f"but collected {len(layer_outputs)}."
            )

        # Calculate temporal mean and standard deviation
        all_features = {}

        for layer_id, representation in layer_outputs.items():

            representation = representation.numpy()

            mean_features = np.mean(representation, axis=0)
            std_features = np.std(representation, axis=0)

            features = {}

            for i in range(len(mean_features)):
                features[f"mert_mean_{i}"] = mean_features[i]
                features[f"mert_std_{i}"] = std_features[i]

            all_features[layer_id] = features

        return all_features
