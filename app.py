import time
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import streamlit as st
import matplotlib.cm as cm
from PIL import Image
from torchvision import models, transforms

# 1. Configuração da página
st.set_page_config(
    page_title="Triagem de AVC por IA",
    page_icon="🧠",
    layout="wide"
)

# Estilo azul limpo para o botão e acabamento geral
st.markdown("""
<style>
div.stButton > button:first-child {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.2rem;
    font-weight: 600;
    width: 100%;
    transition: all 0.2s ease;
}
div.stButton > button:first-child:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

device = torch.device("cpu")
nomes_classes = ["Normal", "Isquemia", "Hemorragia"]

# 2. Pré-processamento Anti-Shortcut Learning (Recorte Craniano)
class RecorteCraniano:
    def __call__(self, img_pil):
        img_np = np.array(img_pil)
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
        if num_labels <= 1:
            return img_pil
        maior_obj = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mascara = (labels == maior_obj).astype(np.uint8)
        limpa = img_np * np.repeat(mascara[:, :, np.newaxis], 3, axis=2)
        x = stats[maior_obj, cv2.CC_STAT_LEFT]
        y = stats[maior_obj, cv2.CC_STAT_TOP]
        w = stats[maior_obj, cv2.CC_STAT_WIDTH]
        h = stats[maior_obj, cv2.CC_STAT_HEIGHT]
        return Image.fromarray(limpa[y:y+h, x:x+w])

limpador = RecorteCraniano()

transform_val = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 3. Grad-CAM
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        output[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

# 4. Carregamento do modelo em cache (carrega uma única vez no servidor)
@st.cache_resource
def carregar_modelo():
    modelo = models.mobilenet_v3_large(weights=None)
    modelo.classifier[3] = nn.Linear(modelo.classifier[3].in_features, 3)
    modelo.load_state_dict(torch.load("melhor_mobilenetv3_limpo.pth", map_location=device))
    modelo.to(device)
    modelo.eval()
    gradcam = GradCAM(modelo, modelo.features[-1])
    return modelo, gradcam

mb_limpo, gradcam_limpo = carregar_modelo()

# 5. Termômetros SVG animados (AVC Hemorrágico e AVC Isquêmico)
def desenhar_svg_termometro(titulo, valor, sufixo_id):
    valor = max(0.0, min(100.0, float(valor)))
    comprimento_arco = 251.33
    offset_final = comprimento_arco * (1 - valor / 100.0)
    anim_id = f"subir_{sufixo_id}_{int(time.time() * 1000)}"

    if valor >= 66:
        cor_status, texto_status = "#ef4444", "Alto Alerta"
    elif valor >= 33:
        cor_status, texto_status = "#eab308", "Atenção"
    else:
        cor_status, texto_status = "#22c55e", "Baixo Risco"

    return f"""
    <div style="flex:1; min-width:140px; display:flex; flex-direction:column; align-items:center; padding:8px 4px;">
        <style>
            @keyframes {anim_id} {{
                from {{ stroke-dashoffset: {comprimento_arco}; }}
                to {{ stroke-dashoffset: {offset_final:.2f}; }}
            }}
            @keyframes fadeNum_{sufixo_id} {{
                from {{ opacity: 0; transform: translateY(5px); }}
                to {{ opacity: 1; transform: translateY(0); }}
            }}
        </style>
        <div style="font-size:14px; font-weight:700; color:#1e293b; margin-bottom:4px; text-align:center;">{titulo}</div>
        <svg viewBox="0 0 200 120" style="width:100%; max-width:210px; overflow:visible;">
            <defs>
                <linearGradient id="grad_{anim_id}" x1="0%" y1="0%" x2="100%" y2="0%">
                    <stop offset="0%" stop-color="#22c55e"/>
                    <stop offset="50%" stop-color="#eab308"/>
                    <stop offset="100%" stop-color="#ef4444"/>
                </linearGradient>
            </defs>
            <path d="M 20 100 A 80 80 0 0 1 180 100"
                  fill="none" stroke="#e2e8f0" stroke-width="14" stroke-linecap="round"/>
            <path d="M 20 100 A 80 80 0 0 1 180 100"
                  fill="none" stroke="url(#grad_{anim_id})" stroke-width="14" stroke-linecap="round"
                  stroke-dasharray="{comprimento_arco}"
                  stroke-dashoffset="{comprimento_arco}"
                  style="animation: {anim_id} 1.2s cubic-bezier(0.22, 1, 0.36, 1) forwards;"/>
            <text x="100" y="88" text-anchor="middle"
                  style="font-size:28px; font-weight:700; fill:#1e293b; animation: fadeNum_{sufixo_id} 0.6s ease-out;">
                {valor:.1f}%
            </text>
            <text x="100" y="108" text-anchor="middle"
                  style="font-size:11px; font-weight:600; fill:{cor_status}; letter-spacing:0.5px; text-transform:uppercase;">
                {texto_status}
            </text>
        </svg>
    </div>
    """

def criar_painel_termometros(prob_hem, prob_isq):
    svg_hem = desenhar_svg_termometro("AVC Hemorrágico", prob_hem, "hem")
    svg_isq = desenhar_svg_termometro("AVC Isquêmico", prob_isq, "isq")
    return f"""
    <div style="display:flex; flex-wrap:wrap; gap:12px; justify-content:center; align-items:center; padding:8px 0; font-family:Inter, system-ui, sans-serif;">
        {svg_hem}
        {svg_isq}
    </div>
    """

# 6. Cabeçalho
st.title("Triagem Assistida de AVC em TC de Crânio")
st.markdown("MobileNetV3-Large (16,2 MB) com **Recorte Craniano** automático e explicabilidade via **Grad-CAM**.")
st.divider()

# 7. Layout em 3 colunas
col1, col2, col3 = st.columns([1, 1.2, 1], gap="large")

with col1:
    st.subheader("1. Tomografia de Crânio")
    arquivo = st.file_uploader("Envie uma imagem de TC (PNG, JPG ou JPEG)", type=["png", "jpg", "jpeg"])
    img_pil = None
    if arquivo is not None:
        img_pil = Image.open(arquivo).convert("RGB")
        st.image(img_pil, caption="TC Original", use_container_width=True)
    analisar = st.button("Analisar Tomografia")

if analisar and img_pil is not None:
    with st.spinner("Processando recorte craniano, classificação e Grad-CAM..."):
        inicio = time.time()
        img_limpa = limpador(img_pil).resize((224, 224))
        tensor = transform_val(img_limpa).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = mb_limpo(tensor)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

        tempo_ms = (time.time() - inicio) * 1000
        pred_idx = int(np.argmax(probs))

        cam = gradcam_limpo.generate(tensor, pred_idx)
        heatmap = (cm.jet(cam)[:, :, :3] * 255).astype(np.uint8)
        sobreposicao = (0.55 * np.array(img_limpa) + 0.45 * heatmap).astype(np.uint8)
        img_gradcam = Image.fromarray(sobreposicao)

    with col2:
        st.subheader("2. Termômetros de Risco")
        st.markdown(criar_painel_termometros(probs[2] * 100, probs[1] * 100), unsafe_allow_html=True)

        st.markdown("#### Probabilidades por Classe")
        st.write(f"**Normal:** {probs[0]*100:.1f}%")
        st.progress(float(probs[0]))
        st.write(f"**AVC Isquêmico:** {probs[1]*100:.1f}%")
        st.progress(float(probs[1]))
        st.write(f"**AVC Hemorrágico:** {probs[2]*100:.1f}%")
        st.progress(float(probs[2]))

        st.info(f"**Classificação Principal:** {nomes_classes[pred_idx]} ({probs[pred_idx]*100:.1f}%)  \n**Tempo total:** {tempo_ms:.1f} ms")

    with col3:
        st.subheader("3. Mapa de Atenção (Grad-CAM)")
        st.image(img_gradcam, caption="Regiões avaliadas pela IA (após Recorte Craniano)", use_container_width=True)
        st.caption("Protótipo acadêmico de pesquisa científica. Não substitui laudo radiológico ou avaliação médica.")
else:
    with col2:
        st.subheader("2. Termômetros de Risco")
        st.markdown(criar_painel_termometros(0, 0), unsafe_allow_html=True)
        st.caption("Envie uma tomografia à esquerda e clique em **Analisar Tomografia**.")
    with col3:
        st.subheader("3. Mapa de Atenção (Grad-CAM)")
        st.caption("O mapa de calor aparecerá aqui após a análise.")
