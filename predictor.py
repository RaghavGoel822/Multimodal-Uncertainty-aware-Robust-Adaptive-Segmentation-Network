import torch
import numpy as np

class MURASPredictor:
    def __init__(self, model, device="cuda"):
        self.model = model
        self.device = device
        self.model.to(device)
        self.model.eval() # Eval mode
        
        # Load Imputer (Dummy/Randomly initialized for demo)
        from models.imputer import ModalityImputer
        self.imputer = ModalityImputer().to(device)
        self.imputer.eval()

    def impute_missing_modality(self, image, missing_indices):
        """
        Hallucinate missing modalities.
        Args:
           image: [4, D, H, W] tensor (masked)
           missing_indices: List of integers (e.g., [1] for T1c)
        Returns:
           hallucinated_image: [4, D, H, W]
        """
        if not missing_indices:
            return image
            
        x = image.unsqueeze(0).to(self.device) # [1, 4, D, H, W]
        
        with torch.no_grad():
            generated_modality = self.imputer(x) # [1, 1, D, H, W]
            
        # Put generated content back into image tensor
        out_image = image.clone()
        for i in missing_indices:
            # Applying same generated content to all missing (simple demo)
            out_image[i] = generated_modality.squeeze(0).squeeze(0).cpu()
            
        return out_image


    def predict(self, image, missing_mask=None, num_passes=20):
        """
        Perform stochastic forward passes to estimate uncertainty.
        
        Args:
            image: [C, D, H, W] tensor (single sample)
            missing_mask: [C] tensor (1=present, 0=absent)
            num_passes: Number of MC dropout passes
            
        Returns:
            mean_prob: [Classes, D, H, W] (Softmaxed)
            uncertainty: [Classes, D, H, W] (Variance or Entropy)
        """
        # Add batch dim
        image = image.unsqueeze(0).to(self.device)
        missing_mask = missing_mask.unsqueeze(0).to(self.device) if missing_mask is not None else None
        
        predictions = []
        survival_preds = []
        
        with torch.no_grad():
            for _ in range(num_passes):
                logits, surv_out = self.model(image, missing_mask=missing_mask)
                probs = torch.softmax(logits, dim=1)
                predictions.append(probs.cpu())
                
                # Survival: [Days, Grade_Logit]
                # Inverse transform days if normalized? Let's assume raw output is log-days or similar.
                # For demo, assume raw output is days/100.
                days = surv_out[0, 0].item() * 100 
                grade_prob = torch.sigmoid(surv_out[0, 1]).item()
                survival_preds.append((days, grade_prob))
                
        # Stack: [N, B, C, D, H, W]
        prediction_stack = torch.stack(predictions)
        
        # 1. Mean Prediction
        mean_prob = torch.mean(prediction_stack, dim=0).squeeze(0) # [C, D, H, W]
        
        # 2. Uncertainty (Pixel-wise Variance)
        uncertainty = torch.var(prediction_stack, dim=0).squeeze(0)
        
        # 3. Survival Aggregation
        surv_days = np.mean([x[0] for x in survival_preds])
        surv_grade = np.mean([x[1] for x in survival_preds])
        
        return mean_prob, uncertainty, {"days": surv_days, "grade_prob": surv_grade}
        
        # Alternative: Predictive Entropy
        # H = - sum(p * log(p))
        # mean_p = torch.mean(prediction_stack, dim=0)
        # entropy = -torch.sum(mean_p * torch.log(mean_p + 1e-8), dim=1) # [B, D, H, W]
        
        return mean_prob, uncertainty
