import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from fpdf import FPDF
import base64

# Function to create Grad-CAM heatmap
def make_gradcam_heatmap(grad_model, img_array, pred_index=None):
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# Function to overlay heatmap on the image
def save_and_display_gradcam(img, heatmap, alpha=0.4):
    heatmap = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    jet_heatmap = tf.keras.preprocessing.image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = tf.keras.preprocessing.image.img_to_array(jet_heatmap)
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = tf.keras.preprocessing.image.array_to_img(superimposed_img)
    return superimposed_img

# Function to create a PDF report
def create_pdf_report(image_path, severity_grade, probability, chart_path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt="Knee Osteoarthrosis Severity Analysis Report", ln=True, align="C")
    pdf.ln(10)
    pdf.cell(200, 10, txt=f"Severity Grade: {severity_grade} - {probability:.2f}%", ln=True, align="L")
    pdf.ln(10)
    pdf.image(image_path, x=10, y=30, w=180)
    pdf.ln(100)
    pdf.image(chart_path, x=10, y=140, w=180)
    pdf.output("report.pdf")

# Function to create a download link for files
def get_binary_file_downloader_html(bin_file, file_label="File"):
    with open(bin_file, "rb") as f:
        data = f.read()
    bin_str = base64.b64encode(data).decode()
    href = f'<a href="data:application/octet-stream;base64,{bin_str}" download="{bin_file}">Download {file_label}</a>'
    return href

# Streamlit App
# icon = Image.open("./img/mdc.png")
st.set_page_config(
    page_title="Severity Analysis of Arthrosis in the Knee",
    # page_icon=icon,
    layout="wide"
)
hide_footer = """
    <style>
        footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_footer, unsafe_allow_html=True)

class_names = ["Healthy", "Doubtful", "Minimal", "Moderate", "Severe"]

# Load the model
model = tf.keras.models.load_model("../src/models/model_Xception_ft.hdf5")
target_size = (224, 224)

# Grad-CAM model
grad_model = tf.keras.models.clone_model(model)
grad_model.set_weights(model.get_weights())
grad_model.layers[-1].activation = None
grad_model = tf.keras.models.Model(
    inputs=[grad_model.inputs],
    outputs=[
        grad_model.get_layer("global_average_pooling2d_1").input,
        grad_model.output,
    ],
)

# Sidebar
with st.sidebar:
    # st.image(icon, width=100)
    st.subheader(":arrow_up: Upload Image")
    uploaded_file = st.file_uploader("Choose an X-ray image", type=["jpg", "jpeg", "png"])

# Main Body
st.title("Severity Analysis of Osteoarthrosis in the Knee")

# Initialize y_pred
y_pred = None

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input Image")
        st.image(uploaded_file, use_column_width=True)

        img = tf.keras.preprocessing.image.load_img(uploaded_file, target_size=target_size)
        img = tf.keras.preprocessing.image.img_to_array(img)
        img_aux = img.copy()

        if st.button("Predict Arthrosis Severity"):
            img_array = np.expand_dims(img_aux, axis=0)
            img_array = np.float32(img_array)
            img_array = tf.keras.applications.xception.preprocess_input(img_array)

            with st.spinner("Analyzing the image..."):
                y_pred = model.predict(img_array)

            y_pred = 100 * y_pred[0]
            probability = np.amax(y_pred)
            number = np.where(y_pred == np.amax(y_pred))
            grade = str(class_names[np.amax(number)])

            st.subheader(":white_check_mark: Prediction Result")
            st.success(f"**Severity Grade:** {class_names[np.amax(number)]} - {probability:.2f}%")

    if y_pred is not None:
        with col2:
            st.subheader("Explainability with Grad-CAM")
            heatmap = make_gradcam_heatmap(grad_model, img_array)
            image = save_and_display_gradcam(img, heatmap)
            st.image(image, use_column_width=True)

            st.subheader("Severity Probability Distribution")
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh(class_names, y_pred, height=0.55, align="center", color='skyblue')
            for i, (c, p) in enumerate(zip(class_names, y_pred)):
                ax.text(p + 2, i - 0.2, f"{p:.2f}%", va='center', ha='left', fontsize=10)
            ax.grid(axis="x", linestyle='--', alpha=0.7)
            ax.set_xlim([0, 120])
            ax.set_xticks(range(0, 101, 20))
            ax.set_xlabel("Probability (%)")
            ax.set_title("Probability Distribution Across Severity Grades")
            fig.tight_layout()
            st.pyplot(fig)

            # Save the chart and Grad-CAM image
            chart_path = "chart.png"
            fig.savefig(chart_path, bbox_inches="tight")
            image_path = "gradcam_image.png"
            image.save(image_path)

            # Create PDF report
            create_pdf_report(image_path, class_names[np.amax(number)], probability, chart_path)

            # Add download button for the PDF report
            st.markdown(get_binary_file_downloader_html("report.pdf", "Report PDF"), unsafe_allow_html=True)

else:
    st.info("Please upload an X-ray image to get started.")

# Footer
st.markdown("---")