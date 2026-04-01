from fpdf import FPDF
import os

class MURASReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'MURAS-Net: Technical Documentation & Code Explanation', 0, 1, 'C')
        self.ln(10)

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 6, title, 0, 1, 'L', 1)
        self.ln(4)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 5, body)
        self.ln()

    def code_block(self, code):
        self.set_font('Courier', '', 9)
        self.set_fill_color(240, 240, 240)
        self.multi_cell(0, 4, code, 0, 'L', 1)
        self.ln(5)

def create_report():
    pdf = MURASReport()
    pdf.add_page()

    # SECTION 1: Introduction
    pdf.chapter_title("1. What is MURAS-Net?")
    pdf.chapter_body(
        "MURAS-Net (Multimodal Uncertainty-aware Robust Adaptive Segmentation Network) is a state-of-the-art "
        "Deep Learning framework designed for Brain Tumour Segmentation using MRI data (BraTS dataset). "
        "Unlike standard U-Nets, MURAS-Net is specifically engineered to be robust against missing modalities "
        "(e.g., if a T2 scan is unavailable) and provides uncertainty estimates for its predictions."
    )

    # SECTION 2: ML Model Architecture
    pdf.chapter_title("2. Machine Learning Model & Why it's the Best")
    pdf.chapter_body(
        "Model: 3D Multi-Encoder U-Net with Attention Fusion.\n\n"
        "Why it's the best for this project:\n"
        "1. Modality Robustness: By using independent encoders, the model prevents 'feature contamination'. "
        "Missing data in one modality doesn't corrupt the others.\n"
        "2. Clinical Relevance: MRI sequences are often missing in real-world hospitals. This model is built for life.\n"
        "3. Uncertainty Awareness: Medical AI shouldn't just guess; it should express doubt. MURAS-Net uses "
        "MC-Dropout to flag regions of the brain where the segmentation is less reliable."
    )

    # SECTION 3: Preprocessing
    pdf.chapter_title("3. Data Preprocessing (Synthetic & Real)")
    pdf.chapter_body(
        "Synthetic Preprocessing: We generate 3D volumes with algorithmic 'tumors' (spheres). "
        "This allows pre-training and validation of the network's ability to handle multi-class labels.\n\n"
        "Real Data (BraTS) Preprocessing:\n"
        "- Z-Score Normalization: Vital because MRI intensities vary across scanners.\n"
        "- Random Modality Dropout: The best preprocessing technique for this project because it "
        "explicitly trains the model to handle missing sequences by randomly zeroing out channels."
    )

    # SECTION 4: Line-by-Line Code Explanation
    pdf.add_page()
    pdf.chapter_title("4. Line-by-Line Code Explanation")

    # 4.1 Fusion
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(0, 10, "4.1 Attention Fusion (layers.py)", 0, 1)
    pdf.code_block(
        "79: masked_features = stacked * mask_expanded\n"
        "82: sum_features = torch.sum(masked_features, dim=1)\n"
        "89: fused = sum_features / count # Normalize by active modalities"
    )
    pdf.chapter_body("Handles missing data by zeroing out the missing modality and normalizing the sum.")

    # 4.2 Uncertainty
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(0, 10, "4.2 MC-Dropout (decoder.py)", 0, 1)
    pdf.code_block(
        "25: self.drop = MCDropout3d(p=0.3)\n"
        "51: x4 = self.drop(x4) # Bottleneck uncertainty"
    )
    pdf.chapter_body("The dropout layer remains active during inference to sample different model states.")

    # 4.3 Data Loader
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(0, 10, "4.3 Random Modality Dropout (loader.py)", 0, 1)
    pdf.code_block(
        "36: random_drop = torch.rand(num_channels) > 0.5\n"
        "47: data['image'] = img * mask_reshape"
    )
    pdf.chapter_body("Crucial for robustness; it forces the model to learn from incomplete data subsets.")

    # 4.4 Main Model
    pdf.add_page()
    pdf.chapter_title("4.4 Full Network Flow (muras_net.py)")
    pdf.code_block(
        "38: self.encoders = nn.ModuleList([ModalityEncoder(...)])\n"
        "66: def forward(self, x, missing_mask=None):\n"
        "74:   modality_inputs = [x[:, i:i+1, ...] for i in range(4)]\n"
        "83:   all_features.append(encoder(modality_inputs[i]))\n"
        "98:   fused = fuser(scale_feats, mask=missing_mask)\n"
        "104:  logits = self.decoder(fused_features_by_scale)"
    )
    pdf.chapter_body(
        "Explanation:\n"
        "1. Initialize Modality-Specific Encoders.\n"
        "2. In forward(), split the 4D input (T1, T1c, T2, FLAIR).\n"
        "3. Pass each to its respective encoder.\n"
        "4. Apply Fusion at every resolution level.\n"
        "5. Decode the fused features into the final segmentation mask."
    )

    pdf.output("MURAS_Net_Explanation.pdf")
    print("PDF Generated: MURAS_Net_Explanation.pdf")

if __name__ == "__main__":
    create_report()
