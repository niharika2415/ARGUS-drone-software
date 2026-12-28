import gc
import os
import tempfile
import cv2
import gdown
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

GDRIVE_FILE_ID = "10m2LIOOFww7eJi5wYwEs7EPrH6BfBtW5"
MODEL_PATH = "argus_bestCBAM2_model_AM2bestacc.keras"
SEQ_LEN = 100
IMG_H, IMG_W = 224, 224
CONF_THRESHOLD = 0.40

CLASS_NAMES = [
    "Abuse", "Arrest", "Arson", "Assault", "Burglary",
    "Explosion", "Fighting", "Normal", "RoadAccident",
    "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism"
]

@tf.keras.utils.register_keras_serializable()
class CBAM(layers.Layer):
    def __init__(self, reduction=16, **kwargs):
        super().__init__(**kwargs)
        self.reduction = reduction
        self.shared_dense_1 = None
        self.shared_dense_2 = None
        self.conv_spatial = layers.Conv2D(
            filters=1, kernel_size=7, padding="same", activation="sigmoid"
        )

    def build(self, input_shape):
        channel = input_shape[-1]
        self.shared_dense_1 = layers.Dense(channel // self.reduction, activation="relu")
        self.shared_dense_2 = layers.Dense(channel)
        super().build(input_shape)

    def call(self, input_feature):
        avg_pool = tf.reduce_mean(input_feature, axis=[1, 2], keepdims=True)
        max_pool = tf.reduce_max(input_feature, axis=[1, 2], keepdims=True)
        avg_out = self.shared_dense_2(self.shared_dense_1(avg_pool))
        max_out = self.shared_dense_2(self.shared_dense_1(max_pool))
        channel_attention = tf.nn.sigmoid(avg_out + max_out)
        x = input_feature * channel_attention

        avg_pool = tf.reduce_mean(x, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(x, axis=-1, keepdims=True)
        concat = tf.concat([avg_pool, max_pool], axis=-1)
        spatial_attention = self.conv_spatial(concat)
        return x * spatial_attention

    def get_config(self):
        config = super().get_config()
        config.update({"reduction": self.reduction})
        return config

    def compute_output_shape(self, input_shape):
        return input_shape

def build_argus_model(seq_len=SEQ_LEN, img_size=(IMG_H, IMG_W), num_classes=len(CLASS_NAMES), feature_dim=512):
    base_cnn = MobileNetV2(
        include_top=False,
        pooling=None,
        input_shape=(img_size[0], img_size[1], 3),
        weights=None
    )
    frames_in = layers.Input(shape=(seq_len, img_size[0], img_size[1], 3), name="frames")
    x = layers.TimeDistributed(base_cnn, name="frame_cnn")(frames_in)
    x = layers.TimeDistributed(CBAM(), name="cbam")(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D(), name="gap")(x)
    x = layers.TimeDistributed(layers.Dense(feature_dim, activation="relu"), name="frame_fc")(x)

    x = layers.Bidirectional(
        layers.LSTM(256, return_sequences=True, dropout=0.3, recurrent_dropout=0.2),
        name="bilstm_1"
    )(x)
    x = layers.Bidirectional(
        layers.LSTM(256, return_sequences=True, dropout=0.3, recurrent_dropout=0.2),
        name="bilstm_2"
    )(x)
    x = layers.TimeDistributed(layers.Dense(512, activation="relu"))(x)

    attn_scores = layers.Dense(128, activation="tanh")(x)
    attn_scores = layers.Dense(1)(attn_scores)
    attn_weights = layers.Softmax(axis=1, name="attn_weights")(attn_scores)

    x = layers.Multiply()([x, attn_weights])
    x = layers.Attention(use_scale=True)([x, x])
    x = layers.GlobalAveragePooling1D(name="attn_pool")(x)

    x = layers.LayerNormalization()(x)
    x = layers.Dense(256, activation="gelu")(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="gelu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    return Model(frames_in, out, name="ARGUS_ViolenceDetector_CBAM")

@st.cache_resource
def load_split_models():
    if not os.path.exists(MODEL_PATH):
        gdown.download(id=GDRIVE_FILE_ID, output=MODEL_PATH, quiet=False)

    full_model = build_argus_model()
    full_model(np.zeros((1, SEQ_LEN, IMG_H, IMG_W, 3), dtype=np.float32))
    full_model.load_weights(MODEL_PATH)

    # Split into lightweight per-frame encoder (runs in small batches) + temporal head
    single_frame_in = layers.Input(shape=(IMG_H, IMG_W, 3))
    f = full_model.get_layer("frame_cnn").layer(single_frame_in)
    f = full_model.get_layer("cbam").layer(f)
    f = full_model.get_layer("gap").layer(f)
    f = full_model.get_layer("frame_fc").layer(f)
    frame_encoder = Model(single_frame_in, f)

    seq_in = layers.Input(shape=(SEQ_LEN, 512))
    t = seq_in
    for layer in full_model.layers[5:]:
        if isinstance(layer, layers.Attention):
            t = layer([t, t])
        elif isinstance(layer, layers.Multiply):
            # Re-apply attention weights from preceding Softmax layer
            t = layer([prev_t, t])
        else:
            if layer.name == "dense_4":
                prev_t = t
            t = layer(t)
    temporal_head = Model(seq_in, t)

    del full_model
    gc.collect()
    return frame_encoder, temporal_head

def extract_frames_fast(video_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip = max(total_frames // SEQ_LEN, 1)

    frames = []
    idx = 0
    while len(frames) < SEQ_LEN:
        ret = cap.grab()
        if not ret:
            break
        if idx % skip == 0:
            ret_dec, frame = cap.retrieve()
            if ret_dec:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_resized = cv2.resize(frame_rgb, (IMG_W, IMG_H))
                frames.append(preprocess_input(frame_resized.astype(np.float32)))
        idx += 1

    cap.release()
    if not frames:
        return None
    while len(frames) < SEQ_LEN:
        frames.append(frames[-1])
    return np.array(frames, dtype=np.float32)

st.title("ARGUS: Drone Surveillance Anomaly Detector")
st.caption("Spatio-Temporal Deep Learning (MobileNetV2 + CBAM + BiLSTM + Temporal Attention)")

uploaded_video = st.file_uploader("Upload a surveillance clip (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
if uploaded_video is not None:
    st.video(uploaded_video)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(uploaded_video.read())
        tmp_path = tmp.name

    try:
        with st.spinner("Extracting frames and running chunked spatio-temporal inference..."):
            frames = extract_frames_fast(tmp_path)
            if frames is None:
                st.error("Could not decode frames from the uploaded video.")
            else:
                frame_encoder, temporal_head = load_split_models()
                # Edit: encoded 10 frames batch size to stay within limits of streamlit launch.
                feats = frame_encoder.predict(frames, batch_size=10, verbose=0)
                del frames
                gc.collect()

                preds = temporal_head.predict(np.expand_dims(feats, axis=0), verbose=0)[0]
                max_conf = float(np.max(preds))
                pred_idx = int(np.argmax(preds))
                pred_class = "Normal" if max_conf < CONF_THRESHOLD else CLASS_NAMES[pred_idx]
                alert_status = "SOS Triggered" if pred_class != "Normal" else "No Threat"

                if alert_status == "SOS Triggered":
                    st.error(f"🚨 **{alert_status}** — Detected: **{pred_class}** ({max_conf * 100:.1f}% confidence)")
                else:
                    st.success(f"✅ **{alert_status}** — Classification: **{pred_class}** ({max_conf * 100:.1f}% confidence)")

                top3_idx = np.argsort(preds)[::-1][:3]
                st.subheader("Top-3 Class Probabilities")
                for idx in top3_idx:
                    st.write(f"- **{CLASS_NAMES[idx]}**: {preds[idx] * 100:.2f}%")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
