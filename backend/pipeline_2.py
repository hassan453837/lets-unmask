import os
import cv2
import json
import hashlib
import base64
import tempfile
import numpy as np
import tensorflow as tf

CFG = {
    'img_size': (224, 224),
    'class_names': ['Real', 'Deepfake', 'Face2Face', 'FaceSwap'],
    'model_path': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'Forensic_Model_Final.keras')
}

def focal_loss(gamma=2.0, alpha=0.25):
    def focal_loss_fixed(y_true, y_pred):
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)
        y_true = tf.cast(y_true, tf.float32)
        focal_weight = tf.where(
            tf.equal(y_true, 1),
            alpha * tf.pow(1. - y_pred, gamma),
            (1 - alpha) * tf.pow(y_pred, gamma)
        )
        bce = tf.where(
            tf.equal(y_true, 1),
            -tf.math.log(y_pred),
            -tf.math.log(1. - y_pred)
        )
        return tf.reduce_mean(focal_weight * bce)
    return focal_loss_fixed

def hash_image(image_path):
    sha256_hash = hashlib.sha256()
    with open(image_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def extract_dual_stream(img_rgb):
    # 1. Face Detection & Crop
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) > 0:
        x, y, w, h = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)[0]
        m = int(w * 0.15)
        face = img_rgb[max(0, y-m):y+h+m, max(0, x-m):x+w+m]
        face = cv2.resize(face, CFG['img_size'], interpolation=cv2.INTER_LANCZOS4)
    else:
        face = cv2.resize(img_rgb, CFG['img_size'])

    # 2. ELA Preprocessing
    _, enc = cv2.imencode('.jpg', face, [cv2.IMWRITE_JPEG_QUALITY, 30])
    decoded = cv2.imdecode(enc, 1)
    ela = cv2.absdiff(face, decoded)
    spatial_input = cv2.addWeighted(face, 0.95, ela, 0.05, 0)
    
    # 3. DCT Frequency Extraction
    gray_f = cv2.cvtColor(spatial_input, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h_f, w_f = gray_f.shape
    blocks = [cv2.dct(gray_f[i:i+8, j:j+8]) for i in range(0, h_f-8, 8) for j in range(0, w_f-8, 8)]
    dct_arr = np.array(blocks)
    freq_vec = np.concatenate([np.mean(dct_arr, axis=0).flatten(), np.std(dct_arr, axis=0).flatten()])
    
    return spatial_input, freq_vec

def compute_gradcam(model, img_batch, dct_batch, layer_name="block14_sepconv2_act"):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs, 
        outputs=[model.get_layer(layer_name).output, model.output]
    )
    
    img_batch = tf.convert_to_tensor(img_batch)
    dct_batch = tf.convert_to_tensor(dct_batch)
    
    with tf.GradientTape() as tape:
        tape.watch(img_batch)
        tape.watch(dct_batch)
        conv_outs, preds = grad_model([img_batch, dct_batch])
        if isinstance(preds, list):
            preds = preds[0]
        class_idx = int(np.argmax(preds[0]))
        loss = preds[:, class_idx]
    
    grads = tape.gradient(loss, conv_outs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outs = conv_outs[0]
    heatmap = conv_outs @ pooled_grads[..., tf.newaxis]
    
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    
    return heatmap.numpy()

def heatmap_to_base64(spatial_img, heatmap):
    h_resized = cv2.resize(heatmap, CFG['img_size'])
    h_color = cv2.applyColorMap(np.uint8(255 * h_resized), cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(spatial_img, 0.6, h_color, 0.4, 0)
    # Convert BGR back to RGB for base64 encoding correctly if we want standard display, 
    # but cv2.imencode expects BGR, so we keep it as BGR. 
    # Actually spatial_img is RGB from our extraction. Let's convert it to BGR for imencode.
    superimposed_bgr = cv2.cvtColor(superimposed, cv2.COLOR_RGB2BGR)
    _, buffer = cv2.imencode('.png', superimposed_bgr)
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return "data:image/png;base64," + b64_str

detection_model = None

def load_model():
    global detection_model
    if detection_model is None:
        detection_model = tf.keras.models.load_model(
            CFG['model_path'], 
            compile=False, 
            custom_objects={'focal_loss_fixed': focal_loss()}
        )

def run_pipeline_2(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    hsh = hash_image(image_path)
    spatial_input, freq_vec = extract_dual_stream(img_rgb)
    
    spatial_input_batch = np.expand_dims(spatial_input.astype(np.float32) / 255.0, axis=0)
    freq_vec_batch = np.expand_dims(freq_vec, axis=0)
    
    preds = detection_model.predict([spatial_input_batch, freq_vec_batch])[0]
    class_idx = np.argmax(preds)
    verdict = CFG['class_names'][class_idx]
    confidence = float(preds[class_idx])
    
    class_scores = {
        CFG['class_names'][i]: float(preds[i]) for i in range(len(CFG['class_names']))
    }
    
    heatmap = compute_gradcam(detection_model, spatial_input_batch, freq_vec_batch)
    heatmap_b64 = heatmap_to_base64(spatial_input, heatmap)
    
    return {
        "pipeline": 2,
        "sha256": hsh,
        "verdict": verdict,
        "confidence": confidence,
        "class_scores": class_scores,
        "heatmap_base64": heatmap_b64,
        "pgd_available": True
    }

if __name__ == "__main__":
    import sys
    test_path = sys.argv[1] if len(sys.argv) > 1 else None
    if not test_path:
        img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        test_path = os.path.join(tempfile.gettempdir(), "test_face.jpg")
        cv2.imwrite(test_path, img)
    load_model()
    result = run_pipeline_2(test_path)
    print("Verdict:", result["verdict"])
    print("Confidence:", result["confidence"])
    print("SHA256:", result["sha256"])
    print("Heatmap length:", len(result["heatmap_base64"]))
