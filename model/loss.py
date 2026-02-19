import torch
import torch.nn as nn


class FastSpeech2Loss(nn.Module):
    """ FastSpeech2 Loss """

    def __init__(self, preprocess_config, model_config):
        super(FastSpeech2Loss, self).__init__()
        self.pitch_feature_level = preprocess_config["preprocessing"]["pitch"][
            "feature"
        ]
        self.energy_feature_level = preprocess_config["preprocessing"]["energy"][
            "feature"
        ]
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()

    def forward(self, inputs, predictions):
        (
            mel_targets,
            _,
            _,
            pitch_targets,
            energy_targets,
            duration_targets,
        ) = inputs[6:]
        (
            mel_predictions,
            postnet_mel_predictions,
            pitch_predictions,
            energy_predictions,
            log_duration_predictions,
            _,
            src_masks,
            mel_masks,
            _,
            _,
        ) = predictions
        src_masks = ~src_masks
        mel_masks = ~mel_masks
        log_duration_targets = torch.log(duration_targets.float() + 1).float()
        mel_targets = mel_targets[:, : mel_masks.shape[1], :].float()
        mel_masks = mel_masks[:, :mel_masks.shape[1]]

        # Ensure all targets and predictions are float32
        log_duration_targets = log_duration_targets.float()
        pitch_targets = pitch_targets.float()
        energy_targets = energy_targets.float()
        mel_targets = mel_targets.float()
        
        # Ensure all predictions are float32
        mel_predictions = mel_predictions.float()
        postnet_mel_predictions = postnet_mel_predictions.float()
        pitch_predictions = pitch_predictions.float()
        energy_predictions = energy_predictions.float()
        log_duration_predictions = log_duration_predictions.float()
        
        log_duration_targets.requires_grad = False
        pitch_targets.requires_grad = False
        energy_targets.requires_grad = False
        mel_targets.requires_grad = False

        # Handle shape mismatches for pitch targets
        if self.pitch_feature_level == "phoneme_level":
            # Align pitch_targets with src_masks if there's a shape mismatch
            if pitch_targets.shape[1] != src_masks.shape[1]:
                print(f"Duration target shape mismatch: {pitch_targets.shape} vs src_masks: {src_masks.shape}")
                if pitch_targets.shape[1] > src_masks.shape[1]:
                    pitch_targets = pitch_targets[:, :src_masks.shape[1]]
                    pitch_predictions = pitch_predictions[:, :src_masks.shape[1]]
                    print(f"Truncated pitch tensors to: {pitch_targets.shape}")
                else:
                    pad_size = src_masks.shape[1] - pitch_targets.shape[1]
                    padding = torch.zeros(pitch_targets.shape[0], pad_size, device=pitch_targets.device, dtype=pitch_targets.dtype)
                    pitch_targets = torch.cat([pitch_targets, padding], dim=1)
                    pitch_predictions = torch.cat([pitch_predictions, padding], dim=1)
                    print(f"Padded pitch tensors to: {pitch_targets.shape}")
            
            pitch_predictions = pitch_predictions.masked_select(src_masks)
            pitch_targets = pitch_targets.masked_select(src_masks)
        elif self.pitch_feature_level == "frame_level":
            # Ensure mel_masks and pitch_predictions have the same sequence length
            min_len = min(mel_masks.size(1), pitch_predictions.size(1))
            if mel_masks.size(1) != pitch_predictions.size(1):
                print(f"Adjusting mel_masks shape from {mel_masks.shape} to match pitch_predictions {pitch_predictions.shape}")
                mel_masks = mel_masks[:, :min_len]
                pitch_predictions = pitch_predictions[:, :min_len]
                pitch_targets = pitch_targets[:, :min_len]
            
            pitch_predictions = pitch_predictions.masked_select(mel_masks)
            pitch_targets = pitch_targets.masked_select(mel_masks)

        # Handle shape mismatches for energy targets
        if self.energy_feature_level == "phoneme_level":
            # Align energy_targets with src_masks if there's a shape mismatch
            if energy_targets.shape[1] != src_masks.shape[1]:
                print(f"Energy target shape mismatch: {energy_targets.shape} vs src_masks: {src_masks.shape}")
                if energy_targets.shape[1] > src_masks.shape[1]:
                    energy_targets = energy_targets[:, :src_masks.shape[1]]
                    energy_predictions = energy_predictions[:, :src_masks.shape[1]]
                    print(f"Truncated energy tensors to: {energy_targets.shape}")
                else:
                    pad_size = src_masks.shape[1] - energy_targets.shape[1]
                    padding = torch.zeros(energy_targets.shape[0], pad_size, device=energy_targets.device, dtype=energy_targets.dtype)
                    energy_targets = torch.cat([energy_targets, padding], dim=1)
                    energy_predictions = torch.cat([energy_predictions, padding], dim=1)
                    print(f"Padded energy tensors to: {energy_targets.shape}")
            
            energy_predictions = energy_predictions.masked_select(src_masks)
            energy_targets = energy_targets.masked_select(src_masks)
        elif self.energy_feature_level == "frame_level":
            # Ensure mel_masks and energy_predictions have the same sequence length
            min_len = min(mel_masks.size(1), energy_predictions.size(1))
            if mel_masks.size(1) != energy_predictions.size(1):
                print(f"Adjusting mel_masks shape from {mel_masks.shape} to match energy_predictions {energy_predictions.shape}")
                mel_masks = mel_masks[:, :min_len]
                energy_predictions = energy_predictions[:, :min_len]
                energy_targets = energy_targets[:, :min_len]
            
            energy_predictions = energy_predictions.masked_select(mel_masks)
            energy_targets = energy_targets.masked_select(mel_masks)

        # Handle shape mismatches for duration targets
        if log_duration_targets.shape[1] != src_masks.shape[1]:
            print(f"Duration target shape mismatch: {log_duration_targets.shape} vs src_masks: {src_masks.shape}")
            if log_duration_targets.shape[1] > src_masks.shape[1]:
                log_duration_targets = log_duration_targets[:, :src_masks.shape[1]]
                print(f"Truncated log_duration_targets to: {log_duration_targets.shape}")
            else:
                pad_size = src_masks.shape[1] - log_duration_targets.shape[1]
                padding = torch.zeros(log_duration_targets.shape[0], pad_size, device=log_duration_targets.device, dtype=log_duration_targets.dtype)
                log_duration_targets = torch.cat([log_duration_targets, padding], dim=1)
                print(f"Padded log_duration_targets to: {log_duration_targets.shape}")
        
        log_duration_predictions = log_duration_predictions.masked_select(src_masks)
        log_duration_targets = log_duration_targets.masked_select(src_masks)

        mel_predictions = mel_predictions.masked_select(mel_masks.unsqueeze(-1))
        postnet_mel_predictions = postnet_mel_predictions.masked_select(
            mel_masks.unsqueeze(-1)
        )
        mel_targets = mel_targets.masked_select(mel_masks.unsqueeze(-1))

        mel_loss = self.mae_loss(mel_predictions, mel_targets)
        postnet_mel_loss = self.mae_loss(postnet_mel_predictions, mel_targets)

        pitch_loss = self.mse_loss(pitch_predictions, pitch_targets)
        energy_loss = self.mse_loss(energy_predictions, energy_targets)
        duration_loss = self.mse_loss(log_duration_predictions, log_duration_targets)

        total_loss = (
            mel_loss + postnet_mel_loss + duration_loss + pitch_loss + energy_loss
        )

        print("Shape of pitch_predictions:", pitch_predictions.shape)
        print("Shape of mel_masks:", mel_masks.shape)

        return (
            total_loss,
            mel_loss,
            postnet_mel_loss,
            pitch_loss,
            energy_loss,
            duration_loss,
        )
