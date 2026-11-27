"""
modelo_proposto.py

Pipeline de legendagem com restauração adaptativa (Seção 3 do texto):

    imagem -> DETECTOR (4 medidas) -> RESTAURAÇÃO (só o necessário) -> legenda

Este arquivo contém o detector, as restaurações e a calibração dos limiares.
O modelo de legendas entra no próximo passo; aqui a imagem restaurada é a saída.

Uso:
    python codigo/modelo_proposto.py --calibrar     # gera resultados/limiares.json
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from degradacoes import carregar_imagem, degradar, para_uint8

RAIZ = Path(__file__).resolve().parent.parent
ARQ_LIMIARES = RAIZ / "resultados" / "limiares.json"

# Parâmetros da Tabela 2 do texto.
GAMA_MIN = 0.3
BILATERAL = {"d": 7, "sigmaColor": 40, "sigmaSpace": 5}
NLM_KAPPA = 1.0
NLM_JANELAS = {"templateWindowSize": 7, "searchWindowSize": 21}
NITIDEZ = {"s": 2.0, "alfa": 1.5}

# Ordem fixa das etapas: (degradação, medida, sentido do teste).
#   "<" -> há degradação quando a medida fica ABAIXO do limiar
#   ">" -> há degradação quando a medida fica ACIMA do limiar
ETAPAS = [
    ("escuro", "brilho", "<"),
    ("jpeg", "blocos", ">"),
    ("ruido", "ruido", ">"),
    ("borramento", "nitidez", "<"),
]


# ---------------------------------------------------------------------------
# Detector: quatro medidas sem referência, todas sobre a luminância Y
# ---------------------------------------------------------------------------

def luminancia(img):
    """Y = 0,299 R + 0,587 G + 0,114 B, em [0, 1]."""
    return img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def medida_brilho(y):
    """Brilho médio mu."""
    return float(y.mean())


def medida_ruido(y):
    """sigma_hat = mediana(|HH1|) / 0,6745 (Donoho e Johnstone, 1994).

    HH1 é a sub-banda diagonal da transformada wavelet de Haar: para cada
    bloco 2x2 [[a, b], [c, d]], o coeficiente é (a - b - c + d) / 2.
    Bordas e regiões lisas quase se anulam nessa conta; o que sobra é ruído.
    """
    h, w = y.shape
    y = y[: h - h % 2, : w - w % 2]                  # dimensões pares
    a, b = y[0::2, 0::2], y[0::2, 1::2]
    c, d = y[1::2, 0::2], y[1::2, 1::2]
    hh = (a - b - c + d) / 2.0
    return float(np.median(np.abs(hh)) / 0.6745)


def medida_nitidez(y):
    """V_L = variância da resposta ao Laplaciano [[0,1,0],[1,-4,1],[0,1,0]].
    ksize=1 no OpenCV corresponde exatamente a esse núcleo 3x3."""
    return float(cv2.Laplacian(y, cv2.CV_32F, ksize=1).var())


def medida_blocos(y):
    """B = D_borda / D_interno.

    D_borda: diferença média entre vizinhos separados por uma fronteira de
    bloco 8x8 do JPEG; D_interno: diferença média entre os demais vizinhos.
    Sem JPEG, B ~ 1; com compressão forte, as fronteiras viram degraus e B > 1.
    """
    dh = np.abs(np.diff(y, axis=1))    # dh[:, j] = |y[:, j+1] - y[:, j]|
    dv = np.abs(np.diff(y, axis=0))
    borda_h = (np.arange(dh.shape[1]) + 1) % 8 == 0
    borda_v = (np.arange(dv.shape[0]) + 1) % 8 == 0

    soma_borda = dh[:, borda_h].sum() + dv[borda_v, :].sum()
    n_borda = dh[:, borda_h].size + dv[borda_v, :].size
    soma_int = dh[:, ~borda_h].sum() + dv[~borda_v, :].sum()
    n_int = dh[:, ~borda_h].size + dv[~borda_v, :].size
    return float((soma_borda / n_borda) / (soma_int / n_int + 1e-8))


MEDIDAS = {
    "brilho": medida_brilho,
    "blocos": medida_blocos,
    "ruido": medida_ruido,
    "nitidez": medida_nitidez,
}


def medir(img, nome):
    return MEDIDAS[nome](luminancia(img))


# ---------------------------------------------------------------------------
# Restaurações: cada uma recebe e devolve float em [0, 1]
# ---------------------------------------------------------------------------

def correcao_gama(img):
    """f_hat = g ** gama, com gama escolhido para levar o brilho médio a 0,5."""
    mu = np.clip(medida_brilho(luminancia(img)), 1e-3, 0.999)
    gama = float(np.clip(np.log(0.5) / np.log(mu), GAMA_MIN, 1.0))
    return np.power(img, gama)


def filtro_bilateral(img):
    """Suaviza degraus pequenos (blocos) preservando bordas fortes.
    Trabalha na escala [0, 255], como na Tabela 2."""
    saida = cv2.bilateralFilter(img * 255.0, **BILATERAL)
    return np.clip(saida / 255.0, 0.0, 1.0)


def non_local_means(img):
    """Filtro NLM com força h = kappa * sigma_hat, proporcional ao ruído medido."""
    sigma = medida_ruido(luminancia(img))
    h = NLM_KAPPA * sigma * 255.0
    saida = cv2.fastNlMeansDenoisingColored(para_uint8(img), None, h, h, **NLM_JANELAS)
    return saida.astype(np.float32) / 255.0


def mascara_nitidez(img):
    """Unsharp masking: f_hat = g + alfa * (g - G_s * g)."""
    suave = cv2.GaussianBlur(img, (0, 0), sigmaX=NITIDEZ["s"])
    return np.clip(img + NITIDEZ["alfa"] * (img - suave), 0.0, 1.0)


RESTAURACOES = {
    "escuro": correcao_gama,
    "jpeg": filtro_bilateral,
    "ruido": non_local_means,
    "borramento": mascara_nitidez,
}


# ---------------------------------------------------------------------------
# Pipeline (Algoritmo 1)
# ---------------------------------------------------------------------------

def detecta(valor, sentido, limiar):
    return valor < limiar if sentido == "<" else valor > limiar


def restaurar(img, limiares):
    """Aplica o Algoritmo 1. Retorna a imagem restaurada, as decisões
    tomadas e as medidas calculadas em cada etapa."""
    decisoes, medidas = {}, {}
    for degradacao, medida, sentido in ETAPAS:
        valor = medir(img, medida)          # recalcula sobre a imagem já tratada
        medidas[medida] = valor
        decisoes[degradacao] = detecta(valor, sentido, limiares[medida])
        if decisoes[degradacao]:
            img = RESTAURACOES[degradacao](img).astype(np.float32)
    return img, decisoes, medidas


def carregar_limiares():
    return json.loads(ARQ_LIMIARES.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Calibração dos limiares
# ---------------------------------------------------------------------------

def melhor_limiar(valores, positivos, sentido):
    """Escolhe o limiar que maximiza a acurácia balanceada,
    (taxa de acerto nos positivos + taxa de acerto nos negativos) / 2."""
    valores = np.asarray(valores)
    positivos = np.asarray(positivos, dtype=bool)
    unicos = np.unique(valores)
    candidatos = (unicos[:-1] + unicos[1:]) / 2      # pontos médios
    melhor = (-1.0, None)
    for t in candidatos:
        pred = valores < t if sentido == "<" else valores > t
        tpr = pred[positivos].mean()
        tnr = (~pred[~positivos]).mean()
        acc = (tpr + tnr) / 2
        if acc > melhor[0]:
            melhor = (acc, float(t))
    return melhor[1], melhor[0]


def calibrar(itens, pasta_imagens):
    """Calibra os limiares etapa por etapa, na mesma ordem do pipeline.

    Para cada imagem de calibração, gera a versão original e as quatro
    degradadas. Em cada etapa: (1) mede todas as versões, (2) escolhe o
    limiar que melhor separa a degradação daquela etapa das demais versões,
    (3) aplica a restauração nas versões detectadas e segue para a próxima
    etapa, exatamente como o pipeline faria.
    """
    condicoes = ["original", "ruido", "borramento", "jpeg", "escuro"]
    versoes = []                  # (id, condição, imagem atual)
    for item in itens:
        img = carregar_imagem(pasta_imagens / item["arquivo"])
        for cond in condicoes:
            versoes.append([item["id"], cond, degradar(img, cond, semente=item["id"])])

    limiares, linhas = {}, []
    for degradacao, medida, sentido in ETAPAS:
        valores = [medir(v[2], medida) for v in versoes]
        positivos = [v[1] == degradacao for v in versoes]
        limiar, acc = melhor_limiar(valores, positivos, sentido)
        limiares[medida] = limiar
        print(f"  {medida:8s} limiar = {limiar:.5f}   acurácia balanceada = {acc:.3f}")

        for v, valor in zip(versoes, valores):
            detectou = detecta(valor, sentido, limiar)
            linhas.append({"id": v[0], "condicao": v[1], "etapa": degradacao,
                           "medida": medida, "valor": valor, "detectou": int(detectou)})
            if detectou:
                v[2] = RESTAURACOES[degradacao](v[2]).astype(np.float32)
    return limiares, linhas


def main():
    parser = argparse.ArgumentParser(description="Detector e restauração adaptativa.")
    parser.add_argument("--calibrar", action="store_true",
                        help="calibra os limiares no conjunto de calibração")
    args = parser.parse_args()
    if not args.calibrar:
        parser.print_help()
        return

    sub = json.loads((RAIZ / "dados" / "subconjunto.json").read_text(encoding="utf-8"))
    print(f"Calibrando com {len(sub['calibracao'])} imagens x 5 condições...")
    limiares, linhas = calibrar(sub["calibracao"], RAIZ / sub["pasta_imagens"])

    ARQ_LIMIARES.parent.mkdir(parents=True, exist_ok=True)
    ARQ_LIMIARES.write_text(json.dumps(limiares, indent=2), encoding="utf-8")

    with open(RAIZ / "resultados" / "calibracao_medidas.csv", "w", newline="", encoding="utf-8") as f:
        escritor = csv.DictWriter(f, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)

    # Resumo: em quantas versões de cada condição cada etapa disparou.
    print("\nTaxa de detecção por condição (linhas) e etapa (colunas):")
    etapas = [e[0] for e in ETAPAS]
    print(f"{'':12s}" + "".join(f"{e:>12s}" for e in etapas))
    for cond in ["original", "ruido", "borramento", "jpeg", "escuro"]:
        taxas = [np.mean([l["detectou"] for l in linhas if l["condicao"] == cond and l["etapa"] == e])
                 for e in etapas]
        print(f"{cond:12s}" + "".join(f"{t:12.2f}" for t in taxas))
    print(f"\nLimiares salvos em {ARQ_LIMIARES}")


if __name__ == "__main__":
    main()
