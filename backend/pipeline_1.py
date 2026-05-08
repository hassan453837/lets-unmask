import os, hashlib, io, cv2, base64
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

CFG = {
    'img_size':      224,
    'openfake_model': os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'deepguard_openfake_best.pt')
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def build_efficientnet():
    m  = models.efficientnet_b0(weights=None)
    nf = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(p=0.3), nn.Linear(nf, 256),
        nn.ReLU(), nn.Dropout(p=0.2), nn.Linear(256, 2)
    )
    return m.to(device)

openfake_model = None

def load_models():
    global openfake_model
    if openfake_model is None:
        openfake_model = build_efficientnet()
        ckpt_o = torch.load(CFG['openfake_model'], map_location=device, weights_only=False)
        openfake_model.load_state_dict(ckpt_o['model_state_dict'])
        openfake_model.eval()

def hash_image(image_path):
    h = hashlib.sha256()
    with open(image_path, 'rb') as f:
        for block in iter(lambda: f.read(4096), b''):
            h.update(block)
    return h.hexdigest()

def restore_evidence(pil_img):
    return pil_img.convert('RGB').resize((CFG['img_size'], CFG['img_size']), Image.LANCZOS)

inf_transform = transforms.Compose([
    transforms.Resize((CFG['img_size'], CFG['img_size'])),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def run_model(pil_img, model):
    tensor = inf_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0]
    
    fake_prob  = probs[0].item()
    real_prob  = probs[1].item()
    verdict    = 'AI-GENERATED' if fake_prob > real_prob else 'REAL'
    confidence = max(fake_prob, real_prob)
    
    return {
        'verdict':    verdict,
        'confidence': confidence,
        'ai_prob':    fake_prob,
        'real_prob':  real_prob
    }

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.hook1 = target_layer.register_forward_hook(self.save_activation)
        self.hook2 = target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove_hooks(self):
        self.hook1.remove()
        self.hook2.remove()

    def __call__(self, x, class_idx=None):
        self.model.eval()
        output = self.model(x)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)
        
        gradients = self.gradients.data.cpu().numpy()[0]
        activations = self.activations.data.cpu().numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (x.shape[3], x.shape[2]))
        cam = cam - np.min(cam)
        if np.max(cam) != 0:
            cam = cam / np.max(cam)
            
        return cam

def generate_heatmap(pil_img, model, original_img_array):
    tensor = inf_transform(pil_img).unsqueeze(0).to(device)
    target_layer = model.features[-1]
    cam_gen = GradCAM(model, target_layer)
    cam = cam_gen(tensor)
    cam_gen.remove_hooks()
    
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    original_resized = cv2.resize(original_img_array, (CFG['img_size'], CFG['img_size']))
    original_resized = np.float32(original_resized) / 255
    
    cam_img = heatmap + original_resized
    cam_img = cam_img / np.max(cam_img)
    
    return np.uint8(255 * cam_img)

def run_pipeline_1(image_path):
    sha256 = hash_image(image_path)
    pil_img = Image.open(image_path).convert('RGB')
    restored = restore_evidence(pil_img)
    
    openfake_result = run_model(restored, openfake_model)
    
    verdict = openfake_result['verdict']
    confidence = openfake_result['confidence']
    
    class_scores = {
        'OpenFake AI-Gen': float(openfake_result['ai_prob']),
        'OpenFake Real': float(openfake_result['real_prob'])
    }
    
    original_img_array = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # We must allow gradients to be computed for Grad-CAM
    # PyTorch models have requires_grad=True for parameters by default.
    cam_img = generate_heatmap(restored, openfake_model, original_img_array)
    _, buffer = cv2.imencode('.jpg', cam_img)
    heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
    heatmap_data_uri = f"data:image/jpeg;base64,{heatmap_base64}"
    
    return {
        "pipeline": 1,
        "sha256": sha256,
        "verdict": verdict,
        "confidence": confidence,
        "class_scores": class_scores,
        "heatmap_base64": heatmap_data_uri
    }

if __name__ == "__main__":
    import sys, tempfile
    test_path = sys.argv[1] if len(sys.argv) > 1 else None
    if not test_path:
        img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
        test_path = os.path.join(tempfile.gettempdir(), "test_img.jpg")
        Image.fromarray(img).save(test_path)
    load_models()
    result = run_pipeline_1(test_path)
    print("Verdict:", result["verdict"])
    print("Confidence:", result["confidence"])
    print("SHA256:", result["sha256"])
