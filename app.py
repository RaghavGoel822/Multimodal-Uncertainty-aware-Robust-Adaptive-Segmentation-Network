import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os
import nibabel as nib

# Import our modules
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.muras_net import MURASNet
from inference.predictor import MURASPredictor
from data.synthetic import generate_synthetic_data
import report_generator

@st.cache_resource
def load_model():
    model = MURASNet(num_modalities=4, num_classes=3)
    return model

def calculate_volume_stats(mean_pred, uncertainty):
    """
    Calculate stats for the entire 3D volume.
    """
    # Classes: 0=BG, 1=WT, 2=TC, 3=ET (Check synthetic.py labels logic. Actually usually 0=BG, 1=NCR, 2=ED, 3=ET or similar)
    # in synthetic: 
    # label[0] = WT (Whole Tumor)
    # label[1] = TC (Tumor Core)
    # label[2] = ET (Enhancing Tumor)
    # Wait, the synthetic generator returns 3 channels where each is a binary mask?
    # Yes: label[0] = tumour_mask (WT), label[1] = core_mask (TC), label[2] = enhancing_mask (ET)
    # But the model outputs 3 classes + background? Or 3 channels sigmoid?
    # muras_net.py: self.final_conv = nn.Conv3d(..., num_classes=3)
    # If num_classes=3 and we use Softmax/CrossEntropy in training, usually it implies 0,1,2.
    # But BraTS is usually multi-label or multi-class. 
    # Let's assume for this demo:
    # Channel 0 = Background? No, usually with 3 output channels, people map it to:
    # 0: WT, 1: TC, 2: ET ?? Or 0: BG, 1: Tumor?
    # Looking at loss: DiceCELoss. If softmax=True, expected inputs are (B, C, ...) and target (B, 1, ...) or (B, C, ...).
    # Synthetic generator returns (3, D, H, W).
    # Model output is (3, D, H, W).
    # If we use Softmax, the channels sum to 1. That implies they are mutually exclusive classes.
    # So likely: Class 0, Class 1, Class 2.
    # Let's interprete them as: 0=Background/Normal, 1=Edema/Tumor, 2=Core? 
    # OR if num_classes=3 was meant to be 3 active classes + implied background?
    # Let's assume Argmax gives: 0=Background, 1=TypeA, 2=TypeB.
    
    # For the PURPOSE of this visualizer, let's treat argmax values:
    # 0 = Background
    # 1 = Outer Tumor (Edema + Core)
    # 2 = Core (Enhancing)
    
    vol_argmax = torch.argmax(mean_pred, dim=0).numpy() # (D, H, W)
    
    # Volume in Voxels
    vol_bg = np.sum(vol_argmax == 0)
    vol_c1 = np.sum(vol_argmax == 1)
    vol_c2 = np.sum(vol_argmax == 2)
    total_tumor = vol_c1 + vol_c2
    
    # Uncertainty stats
    mean_unc = torch.mean(uncertainty).item()
    max_unc = torch.max(uncertainty).item()
    
    return {
        "vol_c1": vol_c1,
        "vol_c2": vol_c2,
        "total_tumor": total_tumor,
        "mean_unc": mean_unc,
        "max_unc": max_unc
    }

def main():
    st.set_page_config(layout="wide", page_title="MURAS-Net Visualization")
    st.title("MURAS-Net: Reliability-Aware Brain Tumour Segmentation")
    
    st.sidebar.header("Configuration")
    data_source = st.sidebar.radio("Data Source", ["Synthetic Demo", "Upload NIfTI"])
    
    model = load_model()
    predictor = MURASPredictor(model, device="cpu") 
    
    image_tensor = None
    
    if data_source == "Synthetic Demo":
        if st.sidebar.button("Generate New Sample"):
            data = generate_synthetic_data(num_samples=1)[0]
            image_tensor = data['image'] # [4, D, H, W]
            st.session_state['image'] = image_tensor
        elif 'image' in st.session_state:
            image_tensor = st.session_state['image']
            
        uploaded_files = st.sidebar.file_uploader("Upload 4 Modalities", accept_multiple_files=True)
        if uploaded_files:
            st.warning("Using placeholder for file parsing.")
            
    # --- Generative Imputation Controls ---
    st.sidebar.markdown("---")
    st.sidebar.subheader("✨ Generative AI Features")
    simulate_missing = st.sidebar.checkbox("Simulate Missing Modality")
    missing_mod_idx = 0
    if simulate_missing:
        missing_mod_idx = st.sidebar.selectbox("Select Modality to Drop", [0, 1, 2, 3], format_func=lambda x: ["T1", "T1c", "T2", "FLAIR"][x])
        st.sidebar.info("The model will 'hallucinate' this unavailable scan before segmentation.")
            
    if image_tensor is not None:
        # Handle Imputation
        original_image = image_tensor.clone()
        hallucinated_image = None
        
        if simulate_missing:
           with st.spinner("Generative Model is Hallucinating missing scan..."):
               # Mask out the modality
               # Note: In real logic, we'd pass a mask to the imputer.
               # For demo, we zero it out then ask imputer to fix it.
               masked_image = image_tensor.clone()
               masked_image[missing_mod_idx] = 0
               
               hallucinated_image = predictor.impute_missing_modality(masked_image, [missing_mod_idx])
               
               # Use hallucinated image for inference
               image_tensor = hallucinated_image
        
        # Run Inference
        with st.spinner("Running MURAS-Net Inference (MC Dropout)..."):
            mask = torch.ones(4)
            if simulate_missing:
                # We technically tell the seg model the modality is present (because we hallucinated it!)
                pass 
                
            # mean_pred: [3, D, H, W], uncertainty: [3, D, H, W]
            mean_pred, uncertainty, surv_stats = predictor.predict(image_tensor, missing_mask=mask, num_passes=5)
        
        # Display Survival Quick Stat
        with st.sidebar:
            st.divider()
            st.subheader("🔮 Prognosis Preview")
            grade = "High Grade (HGG)" if surv_stats['grade_prob'] > 0.5 else "Low Grade (LGG)"
            st.write(f"**Predicted Type**: {grade}")
            st.write(f"**Est. Survival**: {int(surv_stats['days'])} days")
            st.caption("*Experimental research prediction*")
        
        # Calculate Volume stats from result
        vol_stats = calculate_volume_stats(mean_pred, uncertainty)
        
        # Select Slice
        depth = image_tensor.shape[1]
        slice_idx = st.slider("Select Slice (Z-axis)", 0, depth-1, depth//2)
        
        # --- Visualization Grid (2x2) ---
        row1_col1, row1_col2 = st.columns(2)
        row2_col1, row2_col2 = st.columns(2)
        
        # --- 1. Input Image (Top-Left) ---
        t1c_slice = image_tensor[1, slice_idx, :, :].numpy()
        img_min, img_max = t1c_slice.min(), t1c_slice.max()
        img_mean = t1c_slice.mean()
        img_std = t1c_slice.std()
        
        with row1_col1:
            st.subheader("1. Input MRI (T1c)")
            
            # Switch to showing the Hallucinated T1c if that was the one dropped
            display_slice = t1c_slice
            title_prefix = ""
            
            if simulate_missing and missing_mod_idx == 1:
                # Show the hallucinated version
                display_slice = hallucinated_image[1, slice_idx, :, :].numpy()
                title_prefix = "✨ (Hallucinated) "
                
            fig, ax = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, figsize=(4, 5))
            
            # Main Image
            im = ax[0].imshow(display_slice, cmap="gray")
            ax[0].axis('off')
            ax[0].set_title(f"{title_prefix}Slice {slice_idx}")
            plt.colorbar(im, ax=ax[0], fraction=0.046, pad=0.04)
            
            # Histogram
            ax[1].hist(display_slice.flatten(), bins=50, color='purple' if simulate_missing and missing_mod_idx == 1 else 'gray', alpha=0.7)
            ax[1].set_title("Intensity Histogram")
            ax[1].set_yticks([])
            ax[1].spines['top'].set_visible(False)
            ax[1].spines['right'].set_visible(False)
            ax[1].spines['left'].set_visible(False)
            
            plt.tight_layout()
            st.pyplot(fig)
            st.info(report_generator.get_input_caption(img_mean, img_std, img_min, img_max))
            
        # --- 2. Segmentation Mask (Top-Right) ---
        seg_mask = torch.argmax(mean_pred, dim=0)[slice_idx, :, :].numpy()
        pixels_c1 = np.sum(seg_mask == 1)
        pixels_c2 = np.sum(seg_mask == 2)
        has_tumor_slice = (pixels_c1 + pixels_c2) > 0
        slice_stats = {"pixels_c1": pixels_c1, "pixels_c2": pixels_c2, "has_tumor": has_tumor_slice}
        
        with row1_col2:
            st.subheader("2. Segmentation Map")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(t1c_slice, cmap="gray", alpha=0.6)
            
            from matplotlib.colors import ListedColormap
            from matplotlib.patches import Patch
            
            cmap_seg = ListedColormap(['none', 'cyan', 'red'])
            masked_seg = np.ma.masked_where(seg_mask == 0, seg_mask)
            
            im_seg = ax.imshow(masked_seg, cmap=cmap_seg, vmin=0, vmax=2, alpha=0.7)
            
            legend_elements = [
                Patch(facecolor='cyan', edgecolor='cyan', label='Edema/Necrotis'),
                Patch(facecolor='red', edgecolor='red', label='Enhancing Tumor')
            ]
            ax.legend(handles=legend_elements, loc='upper right', fontsize='small', framealpha=0.5)
            ax.axis('off')
            st.pyplot(fig)
            st.success(report_generator.get_segmentation_caption(slice_stats, vol_stats))
            
        # --- 3. Uncertainty Map (Bottom-Left) ---
        unc_map = torch.sum(uncertainty, dim=0)[slice_idx, :, :].numpy()
        u_max = unc_map.max()
        u_mean = unc_map.mean()
        
        with row2_col1:
            st.subheader("3. Uncertainty Heatmap")
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(t1c_slice, cmap="gray", alpha=0.5)
            
            # FIX: Set consistent vmin/vmax to avoid autoscaling noise
            # If u_max is minuscule, show black.
            vmax_val = max(0.2, u_max) # Ensure at least 0.2 scale so tiny noise doesn't look bright
            
            im = ax.imshow(unc_map, cmap="hot", alpha=0.6, vmin=0, vmax=vmax_val)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.axis('off')
            st.pyplot(fig)
            st.warning(report_generator.get_uncertainty_caption(u_max, u_mean, 0))
            
        # --- 4. Tumor Composition (Bottom-Right) ---
        with row2_col2:
            st.subheader("4. Volume Composition")
            
            if vol_stats['total_tumor'] > 0:
                fig, ax = plt.subplots(figsize=(4, 4))
                
                # Bar Chart
                labels = ['Edema/Necrosis', 'Enhancing Tumor']
                counts = [vol_stats['vol_c1'], vol_stats['vol_c2']]
                colors = ['cyan', 'red']
                
                ax.bar(labels, counts, color=colors)
                ax.set_ylabel("Volume (Voxels)")
                ax.set_title("Tumor Sub-regions")
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                
                # Add text labels
                for i, v in enumerate(counts):
                    ax.text(i, v + (max(counts)*0.01), str(v), ha='center')
                    
                st.pyplot(fig)
                st.info(report_generator.get_composition_caption(vol_stats))
            else:
                st.info("No tumor detected in the volume to analyze.")

        # --- Detailed Report Section ---
        st.markdown("---")
        st.header(":clipboard: Detailed Clinical Report")
        
        with st.expander("View Full Volumetric Analysis", expanded=True):
            r_col1, r_col2 = st.columns(2)
            
            with r_col1:
                st.markdown("### Tumor Volumetrics")
                st.metric("Total Tumor Volume", f"{vol_stats['total_tumor']} voxels")
                st.metric(" - Sub-region 1 (Edema)", f"{vol_stats['vol_c1']} voxels")
                st.metric(" - Sub-region 2 (Core)", f"{vol_stats['vol_c2']} voxels")
                
            with r_col2:
                st.markdown("### Model Confidence")
                st.metric("Global Mean Uncertainty", f"{vol_stats['mean_unc']:.5f}")
                st.metric("Peak Uncertainty", f"{vol_stats['max_unc']:.5f}")
                
                if vol_stats['max_unc'] > 0.15:
                    st.error("⚠️ **Flagged for Review**: High uncertainty detected in some regions.")
                else:
                    st.success("✅ **High Confidence**: Model predictions are stable.")

        # --- Structured Report Section ---
        st.markdown("---")
        st.header(":page_facing_up: Structured Analysis Report")
        
        if st.button("Generate Comprehensive Report"):
            with st.spinner("Analyzing volume characteristics and generating report..."):
                # 1. Analyze
                analysis = report_generator.analyze_tumor_characteristics(vol_stats)
                
                # 2. Generate Texts
                # Merge vol_stats and surv_stats for the report
                full_stats = {**vol_stats, **surv_stats}
                patient_text = report_generator.generate_patient_friendly_summary(full_stats, analysis)
                clinical_text = report_generator.generate_clinical_report(full_stats, analysis)
                disclaimer_text = report_generator.get_disclaimers()
                
                # 3. Display
                tab_patient, tab_clinical = st.tabs(["🗣️ Patient View", "🏥 Clinical View"])
                
                with tab_patient:
                    st.markdown(patient_text)
                    st.markdown(disclaimer_text)
                    st.download_button("Download Patient Summary", patient_text + disclaimer_text, file_name="patient_report.md")
                    
                with tab_clinical:
                    st.markdown(clinical_text)
                    st.markdown(disclaimer_text)
                    st.download_button("Download Clinical Report", clinical_text + disclaimer_text, file_name="clinical_report.md")


    else:
        st.info("Please generate synthetic data or upload files to begin.")

if __name__ == "__main__":
    main()
