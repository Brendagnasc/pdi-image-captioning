"""
degradacoes.py

Aplica, de forma controlada e reprodutível, as quatro degradações do
trabalho: ruído gaussiano, borramento gaussiano, compressão JPEG e
baixa iluminação.

Convenção usada em todo o código: uma imagem é um array NumPy float32
com formato (altura, largura, 3), canais RGB e valores entre 0 e 1.

Uso (gera texto/figuras/degradacoes_exemplo.png, para o texto e os slides):
    python codigo/degradacoes.py --exemplo
    python codigo/degradacoes.py --exemplo --imagem caminho/da/foto.jpg
    python codigo/degradacoes.py --exemplo --imagem dados/coco_val2017/imagens/000000402346.jpg \
                                 --saida slides/figuras/degradacoes_exemplo.png
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent

# Intensidade de cada degradação (os mesmos valores vão para o texto).
PARAMETROS = {
    "ruido": {"sigma": 0.10},                 # desvio padrão do ruído, escala [0, 1]
    "borramento": {"sigma": 3.0},             # desvio padrão do núcleo gaussiano, em pixels
    "jpeg": {"qualidade": 10},                # qualidade do JPEG (0 a 100)
    "escuro": {"fator": 0.5, "gama": 2.0},    # g = fator * f ** gama
}

NOMES = {
    "original": "Original",
    "ruido": "Ruído",
    "borramento": "Borramento",
    "jpeg": "JPEG",
    "escuro": "Baixa iluminação",
}


# ---------------------------------------------------------------------------
# Entrada e saída
# ---------------------------------------------------------------------------

def carregar_imagem(caminho):
    """Lê uma imagem do disco como RGB float32 em [0, 1]."""
    img = Image.open(caminho).convert("RGB")      # algumas fotos do COCO são cinza
    return np.asarray(img, dtype=np.float32) / 255.0


def para_uint8(img):
    """Converte [0, 1] float para [0, 255] uint8, arredondando."""
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def para_pil(img):
    """Converte para o formato que os modelos de legenda recebem."""
    return Image.fromarray(para_uint8(img))


# ---------------------------------------------------------------------------
# Degradações: cada uma recebe e devolve uma imagem float em [0, 1]
# ---------------------------------------------------------------------------

def ruido(img, sigma, semente=0):
    """Ruído gaussiano aditivo: g = f + eta, com eta ~ N(0, sigma^2)."""
    gerador = np.random.default_rng(semente)
    eta = gerador.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.clip(img + eta, 0.0, 1.0)


def borramento(img, sigma):
    """Borramento: g = h * f, com h gaussiano. ksize=(0, 0) deixa o OpenCV
    escolher o tamanho do núcleo a partir de sigma."""
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)


def jpeg(img, qualidade):
    """Comprime e descomprime em memória com a qualidade pedida.
    O OpenCV trabalha em BGR, por isso a troca de canais."""
    bgr = cv2.cvtColor(para_uint8(img), cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    if not ok:
        raise RuntimeError("falha ao codificar JPEG")
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def escuro(img, fator, gama):
    """Baixa iluminação: g = fator * f ** gama.
    gama > 1 comprime os tons escuros; fator < 1 reduz o brilho geral."""
    return fator * np.power(img, gama)


FUNCOES = {
    "ruido": ruido,
    "borramento": borramento,
    "jpeg": jpeg,
    "escuro": escuro,
}


def degradar(img, tipo, semente=0):
    """Aplica a degradação `tipo` com os parâmetros de PARAMETROS.
    `semente` só afeta o ruído; usamos o id da imagem para ser reprodutível."""
    if tipo == "original":
        return img
    parametros = dict(PARAMETROS[tipo])
    if tipo == "ruido":
        parametros["semente"] = semente
    return FUNCOES[tipo](img, **parametros).astype(np.float32)


# ---------------------------------------------------------------------------
# Figura de exemplo
# ---------------------------------------------------------------------------

def figura_exemplo(caminho_imagem, saida):
    import matplotlib
    matplotlib.use("Agg")                 # gera o arquivo sem abrir janela
    import matplotlib.pyplot as plt

    img = carregar_imagem(caminho_imagem)
    tipos = ["original", "ruido", "borramento", "jpeg", "escuro"]

    fig, eixos = plt.subplots(1, len(tipos), figsize=(3.2 * len(tipos), 3.0))
    for eixo, tipo in zip(eixos, tipos):
        eixo.imshow(para_uint8(degradar(img, tipo)))
        eixo.set_title(NOMES[tipo], fontsize=12)
        eixo.axis("off")
    fig.tight_layout()

    saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saida, dpi=200, bbox_inches="tight")
    print(f"Figura salva em {saida}")


def main():
    parser = argparse.ArgumentParser(description="Degradações controladas.")
    parser.add_argument("--exemplo", action="store_true", help="gera a figura de exemplo")
    parser.add_argument("--imagem", type=Path, help="imagem usada no exemplo")
    parser.add_argument("--saida", type=Path, default=RAIZ / "texto" / "figuras" / "degradacoes_exemplo.png",
                        help="arquivo da figura")
    args = parser.parse_args()

    if not args.exemplo:
        parser.print_help()
        return

    caminho = args.imagem
    if caminho is None:      # usa a primeira imagem do conjunto de avaliação
        sub = json.loads((RAIZ / "dados" / "subconjunto.json").read_text(encoding="utf-8"))
        caminho = RAIZ / sub["pasta_imagens"] / sub["avaliacao"][0]["arquivo"]

    figura_exemplo(caminho, args.saida)


if __name__ == "__main__":
    main()
