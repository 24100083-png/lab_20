# Lab 20 - Phân loại video
# CNN-RNN (InceptionV3 + GRU)

import os
import numpy as np
import cv2
import keras
from keras import layers
import matplotlib.pyplot as plt
import pandas as pd

# ====================== Cấu hình ======================
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048
EPOCHS = 10

# Tải dataset mẫu
if not os.path.exists("ucf101_top5.tar.gz"):
    print("Đang tải dataset...")
    os.system("wget -q https://github.com/sayakpaul/Action-Recognition-in-TensorFlow/releases/download/v1.0.0/ucf101_top5.tar.gz")
    os.system("tar xf ucf101_top5.tar.gz")

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

print(f"Train: {len(train_df)} videos | Test: {len(test_df)} videos")

# Feature extractor
def build_feature_extractor():
    feature_extractor = keras.applications.InceptionV3(
        weights="imagenet", include_top=False, pooling="avg", input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    preprocess = keras.applications.inception_v3.preprocess_input
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    outputs = feature_extractor(preprocess(inputs))
    return keras.Model(inputs, outputs, name="feature_extractor")

feature_extractor = build_feature_extractor()

def crop_center_square(frame):
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    return frame[(y//2 - min_dim//2):(y//2 + min_dim//2), (x//2 - min_dim//2):(x//2 + min_dim//2)]

def load_video(path, max_frames=MAX_SEQ_LENGTH):
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = crop_center_square(frame)
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = frame[:, :, ::-1]
            frames.append(frame)
            if len(frames) == max_frames:
                break
    finally:
        cap.release()
    return np.array(frames)

# Label processor
label_processor = layers.StringLookup(num_oov_indices=0, vocabulary=np.unique(train_df["tag"]))

# Chuẩn bị dữ liệu
def prepare_videos(df, root_dir):
    num_samples = len(df)
    frame_features = np.zeros((num_samples, MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")
    frame_masks = np.zeros((num_samples, MAX_SEQ_LENGTH), dtype="bool")
    labels = keras.ops.convert_to_numpy(label_processor(df["tag"].values[..., None]))

    for idx, video_name in enumerate(df["video_name"]):
        frames = load_video(os.path.join(root_dir, video_name))
        frames = frames[None, ...]
        length = min(MAX_SEQ_LENGTH, len(frames[0]))
        for j in range(length):
            frame_features[idx, j, :] = feature_extractor.predict(frames[:, j, :][None, ...], verbose=0)
        frame_masks[idx, :length] = 1

    return (frame_features, frame_masks), labels

print("Đang xử lý video... (chờ một chút)")
train_data, train_labels = prepare_videos(train_df, "train")
test_data, test_labels = prepare_videos(test_df, "test")

# Mô hình
def get_model():
    frame_features_input = keras.Input((MAX_SEQ_LENGTH, NUM_FEATURES))
    mask_input = keras.Input((MAX_SEQ_LENGTH,), dtype="bool")

    x = layers.GRU(16, return_sequences=True)(frame_features_input, mask=mask_input)
    x = layers.GRU(8)(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(8, activation="relu")(x)
    output = layers.Dense(len(label_processor.get_vocabulary()), activation="softmax")(x)

    model = keras.Model([frame_features_input, mask_input], output)
    model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model

model = get_model()
model.summary()

# Train
history = model.fit(
    [train_data[0], train_data[1]], train_labels,
    validation_split=0.2,
    epochs=EPOCHS,
    batch_size=8
)

# Đánh giá
loss, acc = model.evaluate([test_data[0], test_data[1]], test_labels)
print(f"\n✅ Test Accuracy: {acc*100:.2f}%")

plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Video Classification')
plt.legend()
plt.show()