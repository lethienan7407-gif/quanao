import numpy as np
import tensorflow as tf
from keras.datasets import fashion_mnist
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from keras.utils import to_categorical

print("🔄 Bước 1: Đang tự động tải bộ dữ liệu Fashion-MNIST từ internet...")
# Keras tự động tải 60,000 ảnh train và 10,000 ảnh test
(X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = fashion_mnist.load_data()

# Danh sách 10 loại quần áo có trong bộ dữ liệu này
CATEGORIES = ['Áo thun', 'Quần dài', 'Áo len', 'Váy đầm', 'Áo khoác', 
              'Sandal', 'Áo sơ mi', 'Giày Sneaker', 'Túi xách', 'Giày boots']
NUM_CLASSES = len(CATEGORIES)

print("🖼️ Bước 2: Đang tự động chuyển đổi định dạng ảnh sang ảnh màu 32x32...")
def preprocess_data(images):
    # 1. Thêm một chiều để biến thành dạng (28, 28, 1)
    images = np.expand_dims(images, axis=-1)
    # 2. Lặp lại kênh màu để biến ảnh xám thành ảnh RGB (28, 28, 3) nhằm khớp với cấu trúc mạng màu
    images = np.repeat(images, 3, axis=-1)
    # 3. Sử dụng TensorFlow để resize toàn bộ ảnh từ 28x28 lên 32x32 (giống hệt CIFAR)
    images_resized = tf.image.resize(images, [32, 32]).numpy()
    # 4. Chuẩn hóa pixel về khoảng [0, 1]
    return images_resized / 255.0

X_train = preprocess_data(X_train_raw)
X_test = preprocess_data(X_test_raw)

# Chuyển nhãn sang dạng One-hot vector
y_train = to_categorical(y_train_raw, num_classes=NUM_CLASSES)
y_test = to_categorical(y_test_raw, num_classes=NUM_CLASSES)

print(f"✅ Tải thành công! Kích thước tập Train: {X_train.shape}")

# --- Bước 3: Xây dựng mạng CNN độ chính xác cao ---
print("🏗️ Bước 3: Khởi tạo cấu trúc mạng CNN...")
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(32, 32, 3)),
    BatchNormalization(),
    Conv2D(32, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Flatten(),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- Bước 4: Tăng cường dữ liệu (Data Augmentation) để người dùng vẽ lệch AI vẫn đoán trúng ---
datagen = ImageDataGenerator(
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)
datagen.fit(X_train)

# --- Bước 5: Tiến hành Huấn luyện ---
print("🚀 Bước 5: Bắt đầu huấn luyện AI (Độ chính xác kỳ vọng > 90%)...")
EPOCHS = 20 # Chạy 20 vòng, mất khoảng vài phút tùy máy tính
BATCH_SIZE = 64

model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=(X_test, y_test)
)

# --- Bước 6: Lưu Model ---
model.save('fashion_model_cnn.h5')
print("🎉 XONG! File 'fashion_model_cnn.h5' đã sẵn sàng phục vụ website của bạn.")