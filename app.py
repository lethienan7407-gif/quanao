import os
import re
import base64
import numpy as np
from io import BytesIO
from PIL import Image
from flask import Flask, render_template, request, jsonify
from keras.models import load_model

app = Flask(__name__)
MODEL_PATH = 'fashion_model_cnn.h5'

# 10 Nhãn chuẩn của bộ dữ liệu Fashion-MNIST
CLASSES = ['Áo thun', 'Quần dài', 'Áo len', 'Váy đầm', 'Áo khoác', 
           'Sandal', 'Áo sơ mi', 'Giày Sneaker', 'Túi xách', 'Giày boots']

if os.path.exists(MODEL_PATH):
    print("🎯 Đã nạp thành công bộ não AI CNN!")
    model = load_model(MODEL_PATH)
else:
    print("❌ Lỗi: Không tìm thấy file fashion_model_cnn.h5!")
    exit()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        image_data = data['image']
        
        # 1. Giải mã chuỗi ảnh Base64
        image_str = re.search(r'base64,(.*)', image_data).group(1)
        image_bytes = base64.b64decode(image_str)
        
        # 2. Mở ảnh gốc từ canvas (đang có hệ màu RGBA - có kênh trong suốt)
        raw_img = Image.open(BytesIO(image_bytes)).convert("RGBA")
        
        # 3. GIẢI PHÁP: Tạo một bức ảnh nền TRẮNG tinh có cùng kích thước
        background = Image.new("RGBA", raw_img.size, (255, 255, 255, 255))
        
        # Dán ảnh vẽ lên nền trắng (giữ nguyên các nét vẽ màu đen)
        final_img = Image.alpha_composite(background, raw_img).convert("RGB")
        
        # 4. Resize về kích thước 32x32 của mô hình
        img_resized = final_img.resize((32, 32))
        
        # 5. Chuyển thành mảng numpy và chuẩn hóa [0, 1]
        img_array = np.array(img_resized) / 255.0
        
        # 6. ĐẢO MÀU: Nền trắng hóa đen (0), Nét vẽ đen hóa trắng (1) -> Giống 100% Fashion MNIST
        img_array = 1.0 - img_array
        
        # 7. Định hình lại khối dữ liệu đưa vào mạng CNN (1, 32, 32, 3)
        img_reshape = img_array.reshape(1, 32, 32, 3)
        
        # 8. Dự đoán kết quả
        predictions = model.predict(img_reshape)
        class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][class_idx])
        
        return jsonify({
            'prediction': CLASSES[class_idx],
            'confidence': f"{confidence * 100:.2f}%"
        })
    except Exception as e:
        print("Lỗi rồi:", str(e))
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)