"""
figuras_slides.py

Gera os gráficos e as miniaturas usados na apresentação (slides/figuras/),
a partir dos CSVs do experimento e das imagens do subconjunto do COCO.

  Gráficos (PDF vetorial, no tamanho em que entram no slide):
    detector_medidas.pdf     medida de cada etapa na calibração x limiar escolhido
    qualidade_custo.pdf      CIDEr x tempo de legenda nas imagens originais
    custo_restauracao.pdf    tempo do detector + restauração por condição
    queda_degradacao.pdf     variação do CIDEr causada por cada degradação
    efeito_restauracao.pdf   CIDEr degradada -> restaurada, com teste de Wilcoxon
    erros_manuais.pdf        classificação manual das legendas por versão

  Miniaturas (JPEG, em slides/figuras/miniaturas/):
    mot_*.jpg     uma cena com as quatro degradações (motivação)
    capa_*.jpg    outra cena, colorida, com as quatro degradações (capa)
    pipe_*.jpg    exemplo do pipeline (borrada -> restaurada)
    rest_*.jpg    recortes antes/depois de cada técnica de restauração

Uso:
    python codigo/figuras_slides.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import wilcoxon

from degradacoes import carregar_imagem, degradar, para_uint8
from modelo_proposto import carregar_limiares, restaurar

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
SAIDA = RAIZ / "slides" / "figuras"
MINI = SAIDA / "miniaturas"

MODELOS = ["blip", "git", "florence2"]
NOME_MODELO = {"blip": "BLIP", "git": "GIT", "florence2": "Florence-2"}
DEGRADACOES = ["ruido", "borramento", "jpeg", "escuro"]
NOME_DEG = {"ruido": "Ruído", "borramento": "Borramento", "jpeg": "JPEG", "escuro": "Baixa iluminação"}

# Paleta (validada com o validador de paletas: laranja x azul passa em todos os testes)
LARANJA = "#eb6834"      # imagem degradada
AZUL = "#2a78d6"         # imagem restaurada / método
AQUA, VIOLETA, VERMELHO = "#1baf7a", "#6250d6", "#e34948"
TINTA, TINTA2, MUDO = "#0b0b0b", "#52514e", "#898781"
GRADE, EIXO = "#e1e0d9", "#c3c2b7"
CM = 1 / 2.54

plt.rcParams.update({
    "font.family": "Liberation Sans",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "axes.labelcolor": TINTA2,
    "axes.edgecolor": EIXO,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TINTA2,
    "ytick.color": TINTA2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.transparent": True,
})


def br(texto):
    """Número no padrão brasileiro: vírgula decimal e sinal de menos tipográfico."""
    return texto.replace(".", ",").replace("-", "\u2212")


def eixo_br(ax, eixo="x", casas=None):
    fmt = matplotlib.ticker.FuncFormatter(
        lambda v, _: br(f"{v:g}" if casas is None else f"{v:.{casas}f}"))
    (ax.xaxis if eixo == "x" else ax.yaxis).set_major_formatter(fmt)


def ler_csv(nome):
    with open(RES / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def salvar(fig, nome):
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / nome, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  {SAIDA / nome}")


def grade_x(ax):
    ax.grid(axis="x", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


def grade_y(ax):
    ax.grid(axis="y", color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Método: o que o detector mede na calibração
# ---------------------------------------------------------------------------

def figura_detector():
    linhas = ler_csv("calibracao_medidas.csv")
    limiares = carregar_limiares()
    etapas = [("escuro", "brilho", r"Brilho médio $\mu$", False),
              ("jpeg", "blocos", r"Blocagem $B$", False),
              ("ruido", "ruido", r"Ruído $\hat\sigma$", True),
              ("borramento", "nitidez", r"Nitidez $V_L$", True)]
    rng = np.random.default_rng(0)
    fig, eixos = plt.subplots(1, 4, figsize=(14.6 * CM, 3.3 * CM))
    for ax, (deg, medida, titulo, log) in zip(eixos, etapas):
        pos = np.array([float(l["valor"]) for l in linhas if l["etapa"] == deg and l["condicao"] == deg])
        neg = np.array([float(l["valor"]) for l in linhas if l["etapa"] == deg and l["condicao"] != deg])
        for k, (v, cor) in enumerate(((neg, MUDO), (pos, LARANJA))):
            ax.scatter(v, k + rng.uniform(-0.28, 0.28, len(v)), s=4, color=cor, alpha=0.55, linewidths=0)
        ax.axvline(limiares[medida], color=TINTA, linewidth=1.2)
        ax.text(limiares[medida], 1.62, r" $\tau$", color=TINTA, fontsize=8, va="center")
        if log:
            ax.set_xscale("log")
        else:
            eixo_br(ax)
        ax.set_ylim(-0.6, 1.8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["demais", "com a\ndegradação"] if ax is eixos[0] else [])
        ax.set_title(titulo, loc="left")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", labelsize=6.5)
        grade_x(ax)
    fig.tight_layout(w_pad=0.6)
    salvar(fig, "detector_medidas.pdf")


# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------

def metricas():
    return {(l["modelo"], l["condicao"]): l for l in ler_csv("metricas.csv")}


def figura_qualidade_custo(m):
    fig, ax = plt.subplots(figsize=(6.6 * CM, 4.6 * CM))
    for mod in MODELOS:
        t, c = float(m[(mod, "original")]["tempo_ms"]), float(m[(mod, "original")]["CIDEr"])
        ax.scatter(t, c, s=46, color=AZUL, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(f"{NOME_MODELO[mod]}\n{br(f'{c:.2f}')} · {t:.0f} ms", (t, c), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color=TINTA)
    ax.set_xscale("log")
    ax.set_xlim(20, 600)
    ax.set_xticks([25, 50, 100, 200, 400])
    ax.set_xticklabels(["25", "50", "100", "200", "400"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0.9, 1.8)
    eixo_br(ax, "y", casas=1)
    ax.set_xlabel("tempo por legenda (ms, escala log)")
    ax.set_ylabel("CIDEr (imagens originais)")
    grade_y(ax)
    fig.tight_layout()
    salvar(fig, "qualidade_custo.pdf")


def figura_custo_restauracao(m):
    rest = ler_csv("restauracao.csv")
    conds = ["original", "escuro", "borramento", "jpeg", "ruido"]
    nomes = {"original": "Original", **NOME_DEG}
    medias = [np.mean([float(l["tempo_restauracao_ms"]) for l in rest if l["condicao"] == c]) for c in conds]
    fig, ax = plt.subplots(figsize=(6.6 * CM, 4.6 * CM))
    y = np.arange(len(conds))[::-1]
    ax.barh(y, medias, height=0.5, color=AZUL)
    for yi, v in zip(y, medias):
        ax.text(1.02, yi, f"{v:.0f} ms", va="center", ha="left", fontsize=7.5, color=TINTA,
                transform=ax.get_yaxis_transform())
    for mod in ("git", "florence2"):
        t = float(m[(mod, "original")]["tempo_ms"])
        ax.axvline(t, ymax=0.84, color=TINTA2, linewidth=0.9)
        ax.text(t, len(conds) - 0.2, f"legenda\n{NOME_MODELO[mod]}", ha="center", va="bottom",
                fontsize=6.5, color=TINTA2)
    ax.set_yticks(y)
    ax.set_yticklabels([nomes[c] for c in conds])
    ax.set_xlim(0, 340)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_ylim(-0.6, len(conds) + 0.5)
    ax.set_xlabel("detector + restauração (ms)")
    ax.spines["left"].set_visible(False)
    grade_x(ax)
    fig.tight_layout()
    salvar(fig, "custo_restauracao.pdf")


def figura_queda(m):
    fig, eixos = plt.subplots(1, 3, figsize=(14.6 * CM, 4.4 * CM), sharey=True)
    x = np.arange(len(DEGRADACOES))
    for ax, mod in zip(eixos, MODELOS):
        o = float(m[(mod, "original")]["CIDEr"])
        var = [100 * (float(m[(mod, d)]["CIDEr"]) - o) / o for d in DEGRADACOES]
        ax.bar(x, var, width=0.5, color=LARANJA)
        for xi, v in zip(x, var):
            ax.text(xi, v + (1.2 if v >= 0 else -1.2), f"{v:+.0f}%".replace("-", "−"),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=TINTA)
        ax.axhline(0, color=EIXO, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Ruído", "Borram.", "JPEG", "Escura"])
        ax.set_title(NOME_MODELO[mod], loc="left")
        ax.spines["bottom"].set_visible(False)
        grade_y(ax)
    eixos[0].set_ylim(-32, 12)
    eixos[0].set_ylabel("variação do CIDEr\nem relação à original (%)")
    fig.tight_layout(w_pad=1.0)
    salvar(fig, "queda_degradacao.pdf")


def estrelas(p):
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def figura_efeito(m):
    leg = ler_csv("legendas_avaliadas.csv")
    cider = defaultdict(dict)
    for l in leg:
        cider[(l["modelo"], l["condicao"])][l["id"]] = float(l["cider"])
    fig, eixos = plt.subplots(1, 3, figsize=(14.6 * CM, 5.0 * CM), sharex=True, sharey=True)
    y = np.arange(len(DEGRADACOES))[::-1]
    for ax, mod in zip(eixos, MODELOS):
        o = float(m[(mod, "original")]["CIDEr"])
        ax.axvline(o, color=TINTA2, linewidth=0.9, zorder=1)
        for yi, d in zip(y, DEGRADACOES):
            g = float(m[(mod, d)]["CIDEr"])
            r = float(m[(mod, f"{d}+restaurada")]["CIDEr"])
            ids = sorted(cider[(mod, d)])
            p = wilcoxon([cider[(mod, d)][i] for i in ids], [cider[(mod, f"{d}+restaurada")][i] for i in ids]).pvalue
            ax.plot([g, r], [yi, yi], color=EIXO, linewidth=2.2, solid_capstyle="round", zorder=2)
            ax.scatter([g], [yi], s=42, color=LARANJA, edgecolors="white", linewidths=1.5, zorder=3)
            ax.scatter([r], [yi], s=42, color=AZUL, edgecolors="white", linewidths=1.5, zorder=4)
            delta = "0,00" if abs(r - g) < 0.005 else br(f"{r - g:+.2f}")
            ax.text(1.03, yi, delta + estrelas(p), ha="left", va="center",
                    fontsize=7, color=TINTA, transform=ax.get_yaxis_transform())
        ax.set_title(NOME_MODELO[mod], loc="left")
        ax.text(1.03, len(DEGRADACOES) - 0.45, "Δ", ha="left", va="bottom", fontsize=7,
                color=TINTA2, transform=ax.get_yaxis_transform())
        ax.spines["left"].set_visible(False)
        grade_x(ax)
        eixo_br(ax, casas=1)
    eixos[0].set_yticks(y)
    eixos[0].set_yticklabels([NOME_DEG[d] for d in DEGRADACOES])
    eixos[0].set_xlim(0.9, 1.62)
    eixos[0].set_xticks([1.0, 1.2, 1.4, 1.6])
    eixos[0].set_ylim(-0.6, len(DEGRADACOES) - 0.1)
    for ax in eixos:
        ax.set_xlabel("CIDEr")
    h1 = plt.Line2D([], [], marker="o", linestyle="", color=LARANJA, markersize=6, label="degradada")
    h2 = plt.Line2D([], [], marker="o", linestyle="", color=AZUL, markersize=6, label="com restauração")
    h3 = plt.Line2D([], [], color=TINTA2, linewidth=0.9, label="imagem original")
    fig.legend(handles=[h1, h2, h3], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=2.2)
    salvar(fig, "efeito_restauracao.pdf")


def figura_erros():
    linhas = ler_csv("analise_manual.csv")
    versoes = [("original", "Original"), ("degradada", "Degradada"), ("restaurada", "Restaurada")]
    partes = [("correta", "correta", AQUA, "white"),
              ("outros", "outros erros", VIOLETA, "white"),
              ("objeto_trocado", "objeto trocado", VERMELHO, "white")]
    fig, ax = plt.subplots(figsize=(8.0 * CM, 3.6 * CM))
    y = np.arange(len(versoes))[::-1]
    for yi, (v, _) in zip(y, versoes):
        erros = [l["erro"] for l in linhas if l["versao"] == v]
        cont = {"correta": erros.count("correta"), "objeto_trocado": erros.count("objeto_trocado")}
        cont["outros"] = len(erros) - cont["correta"] - cont["objeto_trocado"]
        x0 = 0
        for chave, _, cor, tinta in partes:
            w = cont[chave]
            ax.barh(yi, w - 0.4, left=x0 + 0.2, height=0.55, color=cor)   # 0,4 = vão entre os blocos
            if w >= 4:
                ax.text(x0 + 1.2, yi, str(w), va="center", ha="left", fontsize=7.5, color=tinta, fontweight="bold")
            x0 += w
        ax.text(61, yi, f"{cont['objeto_trocado']} troca{'s' if cont['objeto_trocado'] != 1 else ''}",
                va="center", fontsize=7.5, color=TINTA)
    ax.set_yticks(y)
    ax.set_yticklabels([n for _, n in versoes])
    ax.set_xlim(0, 68)
    ax.set_xticks([])
    for lado in ("left", "bottom"):
        ax.spines[lado].set_visible(False)
    alcas = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in partes]
    ax.legend(alcas, [n for _, n, _, _ in partes], loc="upper center", ncol=3,
              bbox_to_anchor=(0.45, 1.3), handlelength=1.0, handleheight=0.8)
    fig.tight_layout()
    salvar(fig, "erros_manuais.pdf")


# ---------------------------------------------------------------------------
# Miniaturas
# ---------------------------------------------------------------------------

def salvar_mini(img, nome, largura=520, recorte=None):
    pil = Image.fromarray(para_uint8(img))
    if recorte:
        pil = pil.crop(recorte)
    if pil.width > largura:
        pil = pil.resize((largura, round(pil.height * largura / pil.width)), Image.LANCZOS)
    MINI.mkdir(parents=True, exist_ok=True)
    pil.save(MINI / f"{nome}.jpg", quality=90)


def miniaturas():
    sub = json.loads((RAIZ / "dados" / "subconjunto.json").read_text(encoding="utf-8"))
    itens = {it["id"]: it for it in sub["avaliacao"]}
    pasta = RAIZ / sub["pasta_imagens"]
    limiares = carregar_limiares()

    # motivação: mulher com guarda-chuva (o Florence-2 erra em três das quatro degradações)
    i = 60052
    f = carregar_imagem(pasta / itens[i]["arquivo"])
    salvar_mini(f, "mot_original", 420)
    for d in DEGRADACOES:
        salvar_mini(degradar(f, d, semente=i), f"mot_{d}", 420)

    # pipeline: gatinho borrado (exemplo de maior ganho do CIDEr)
    i = 118515
    f = carregar_imagem(pasta / itens[i]["arquivo"])
    g = degradar(f, "borramento", semente=i)
    salvar_mini(g, "pipe_entrada", 420)
    salvar_mini(restaurar(g, limiares)[0], "pipe_restaurada", 420)

    # técnicas de restauração: recorte com bordas (flor) e superfícies lisas (tomates)
    i = 402346
    f = carregar_imagem(pasta / itens[i]["arquivo"])
    caixa = (130, 120, 450, 360)
    for d in DEGRADACOES:
        g = degradar(f, d, semente=i)
        salvar_mini(g, f"rest_{d}_antes", 360, caixa)
        salvar_mini(restaurar(g, limiares)[0], f"rest_{d}_depois", 360, caixa)

    # capa: a mesma cena colorida com as quatro degradações, recortada em 3:2
    salvar_mini(f, "capa_original", 420, (0, 27, 640, 453))
    for d in DEGRADACOES:
        salvar_mini(degradar(f, d, semente=i), f"capa_{d}", 420, (0, 27, 640, 453))
    print(f"  {MINI}/  (miniaturas)")


def main():
    m = metricas()
    print("Gráficos:")
    figura_detector()
    figura_qualidade_custo(m)
    figura_custo_restauracao(m)
    figura_queda(m)
    figura_efeito(m)
    figura_erros()
    print("Miniaturas:")
    miniaturas()


if __name__ == "__main__":
    main()
