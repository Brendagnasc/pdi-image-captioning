"""
analise.py

Transforma os CSVs do experimento em material para o texto e os slides:

  texto/tabelas/tab_original.tex    métricas nas imagens originais + tempo
  texto/tabelas/tab_robustez.tex    CIDEr e CLIPScore: degradada x restaurada,
                                    com teste de Wilcoxon pareado
  texto/tabelas/tab_limiares.tex    limiares calibrados do detector
  texto/tabelas/tab_detector.tex    taxa de detecção no conjunto de avaliação
  texto/tabelas/tab_custo.tex       tempo de restauração por condição
  texto/figuras/robustez.png        gráfico degradada x restaurada x original
  texto/figuras/exemplo_legendas.png  exemplo qualitativo (maior ganho)
  texto/figuras/exemplo_ruido.png     exemplo qualitativo (maior perda, ruído)
  slides/figuras/exemplo_*.png        os mesmos exemplos sem as legendas (vão no slide)
  resultados/analise_manual.csv     planilha para a classificação manual de erros
  texto/tabelas/tab_erros.tex       contagem dos erros (depois da planilha preenchida)

Uso:
    python codigo/analise.py
"""

import csv
import json
import random
import textwrap
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"
TABELAS = RAIZ / "texto" / "tabelas"
FIGURAS = RAIZ / "texto" / "figuras"
FIG_SLIDES = RAIZ / "slides" / "figuras"

MODELOS = ["blip", "git", "florence2"]
NOME_MODELO = {"blip": "BLIP", "git": "GIT", "florence2": "Florence-2"}
DEGRADACOES = ["ruido", "borramento", "jpeg", "escuro"]
NOME_DEG = {"original": "Original", "ruido": "Ruído", "borramento": "Borramento",
            "jpeg": "JPEG", "escuro": "Baixa iluminação"}
ETAPAS = ["escuro", "jpeg", "ruido", "borramento"]   # ordem do pipeline
NOME_ETAPA = {"escuro": "Gama", "jpeg": "Bilateral", "ruido": "NLM", "borramento": "Nitidez"}

COR_RESTAURADA = "#257de0"   # azul (série 1)
COR_DEGRADADA = "#f47230"    # laranja (série 2)
COR_REFERENCIA = "#666666"   # texto secundário


def ler_csv(nome):
    with open(RES / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x, casas=3):
    """Número com vírgula decimal, como no texto em português."""
    return f"{x:.{casas}f}".replace(".", ",")


def salvar_tabela(nome, conteudo):
    TABELAS.mkdir(parents=True, exist_ok=True)
    (TABELAS / nome).write_text(conteudo, encoding="utf-8")
    print(f"  {TABELAS / nome}")


# ---------------------------------------------------------------------------
# Tabelas
# ---------------------------------------------------------------------------

def tabela_original(metricas):
    linhas = []
    for m in MODELOS:
        r = metricas.get((m, "original"))
        if r is None:
            continue
        linhas.append(f"{NOME_MODELO[m]} & {num(r['BLEU-4'])} & {num(r['ROUGE-L'])} & "
                      f"{num(r['CIDEr'])} & {num(r['CLIPScore'])} & {num(r['tempo_ms'], 1)} \\\\")
    salvar_tabela("tab_original.tex", r"""\begin{table}[!ht]
\centering
\caption{Desempenho dos modelos nas imagens originais do conjunto de avaliação e tempo médio de geração por imagem.}
\label{tab:original}
\small
\begin{tabular}{|l|c|c|c|c|c|}
\hline
\textbf{Modelo} & \textbf{BLEU-4} & \textbf{ROUGE-L} & \textbf{CIDEr} & \textbf{CLIPScore} & \textbf{Tempo (ms)} \\
\hline
""" + "\n\\hline\n".join(linhas) + r"""
\hline
\end{tabular}
\end{table}
""")


def estrelas(p):
    return "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else ""


def tabela_robustez(metricas, por_legenda):
    """CIDEr e CLIPScore de cada degradação: sem e com restauração.
    O teste de Wilcoxon pareado compara, imagem a imagem, as duas versões."""
    corpo = []
    for d in DEGRADACOES:
        blocos = []
        for m in MODELOS:
            celulas = []
            for met, chave in (("CIDEr", "cider"), ("CLIPScore", "clipscore")):
                a = por_legenda[(m, d)]
                b = por_legenda[(m, f"{d}+restaurada")]
                ids = sorted(set(a) & set(b))
                x = np.array([a[i][chave] for i in ids])
                y = np.array([b[i][chave] for i in ids])
                p = wilcoxon(x, y).pvalue if np.any(x != y) else 1.0
                deg = metricas[(m, d)][met]
                res = metricas[(m, f"{d}+restaurada")][met]
                negrito = res > deg
                txt_res = (r"\textbf{" + num(res) + "}" if negrito else num(res)) + estrelas(p)
                celulas.append(f"{num(deg)} & {txt_res}")
            blocos.append(f"{NOME_MODELO[m]} & " + " & ".join(celulas) + r" \\")
        corpo.append(rf"\multirow{{3}}{{*}}{{{NOME_DEG[d]}}} & " + blocos[0] + "\n"
                     + "\n".join(" & " + b for b in blocos[1:]))
    salvar_tabela("tab_robustez.tex", r"""\begin{table}[!ht]
\centering
\caption{CIDEr e CLIPScore nas imagens degradadas, sem e com o pipeline de restauração. Em negrito, os casos em que a restauração melhorou a métrica; $^{*}$ e $^{**}$ indicam diferença significativa pelo teste de Wilcoxon pareado ($p<0{,}05$ e $p<0{,}01$).}
\label{tab:robustez}
\small
\begin{tabular}{|l|l|c|c|c|c|}
\hline
 & & \multicolumn{2}{c|}{\textbf{CIDEr}} & \multicolumn{2}{c|}{\textbf{CLIPScore}} \\
\textbf{Degradação} & \textbf{Modelo} & \textbf{Degradada} & \textbf{Restaurada} & \textbf{Degradada} & \textbf{Restaurada} \\
\hline
""" + "\n\\hline\n".join(corpo) + r"""
\hline
\end{tabular}
\end{table}
""")


def tabela_detector(restauracao):
    """Fração das imagens de cada condição em que cada etapa foi acionada."""
    taxas = defaultdict(list)
    for r in restauracao:
        for e in ETAPAS:
            taxas[(r["condicao"], e)].append(int(r[f"detectou_{e}"]))
    linhas = []
    for c in ["original"] + DEGRADACOES:
        valores = []
        for e in ETAPAS:
            v = np.mean(taxas[(c, e)])
            valores.append(r"\textbf{" + num(v, 2) + "}" if c == e else num(v, 2))
        linhas.append(f"{NOME_DEG[c]} & " + " & ".join(valores) + r" \\")
    salvar_tabela("tab_detector.tex", r"""\begin{table}[!ht]
\centering
\caption{Fração das imagens do conjunto de avaliação em que cada etapa de restauração foi acionada, por condição de entrada. A diagonal (em negrito) corresponde às detecções corretas.}
\label{tab:detector}
\small
\begin{tabular}{|l|c|c|c|c|}
\hline
\textbf{Entrada} & \textbf{Gama} & \textbf{Bilateral} & \textbf{NLM} & \textbf{Nitidez} \\
\hline
""" + "\n\\hline\n".join(linhas) + r"""
\hline
\end{tabular}
\end{table}
""")
    return {(c, e): float(np.mean(v)) for (c, e), v in taxas.items()}


def tabela_limiares():
    lim = json.loads((RES / "limiares.json").read_text(encoding="utf-8"))
    linhas = [
        rf"Brilho médio $\mu$ & $\mu < \tau_\mu$ & {num(lim['brilho'], 4)} \\",
        rf"Artefatos de bloco $B$ & $B > \tau_B$ & {num(lim['blocos'], 4)} \\",
        rf"Ruído $\hat{{\sigma}}$ & $\hat{{\sigma}} > \tau_\sigma$ & {num(lim['ruido'], 4)} \\",
        rf"Nitidez $V_L$ & $V_L < \tau_L$ & {num(lim['nitidez'], 6)} \\",
    ]
    salvar_tabela("tab_limiares.tex", r"""\begin{table}[!ht]
\centering
\caption{Limiares do detector obtidos no conjunto de calibração.}
\label{tab:limiares}
\small
\begin{tabular}{|l|c|c|}
\hline
\textbf{Medida} & \textbf{Regra} & \textbf{Limiar} \\
\hline
""" + "\n\\hline\n".join(linhas) + r"""
\hline
\end{tabular}
\end{table}
""")


def tabela_custo(restauracao):
    tempos = defaultdict(list)
    for r in restauracao:
        tempos[r["condicao"]].append(float(r["tempo_restauracao_ms"]))
    linhas = [f"{NOME_DEG[c]} & {num(np.mean(tempos[c]), 1)} & {num(np.median(tempos[c]), 1)} \\\\"
              for c in ["original"] + DEGRADACOES]
    salvar_tabela("tab_custo.tex", r"""\begin{table}[!ht]
\centering
\caption{Tempo do módulo de detecção e restauração por imagem, executado em CPU.}
\label{tab:custo}
\small
\begin{tabular}{|l|c|c|}
\hline
\textbf{Entrada} & \textbf{Média (ms)} & \textbf{Mediana (ms)} \\
\hline
""" + "\n\\hline\n".join(linhas) + r"""
\hline
\end{tabular}
\end{table}
""")


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def figura_robustez(metricas):
    """Uma coluna por modelo, uma linha por métrica. Barras: degradada x
    restaurada; linha tracejada: desempenho nas imagens originais."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eixos = plt.subplots(2, 3, figsize=(11, 5.6), sharey="row")
    x = np.arange(len(DEGRADACOES))
    larg = 0.36
    for col, m in enumerate(MODELOS):
        for lin, met in enumerate(["CIDEr", "CLIPScore"]):
            ax = eixos[lin, col]
            deg = [metricas[(m, d)][met] for d in DEGRADACOES]
            res = [metricas[(m, f"{d}+restaurada")][met] for d in DEGRADACOES]
            ax.bar(x - larg / 2 - 0.01, deg, larg, color=COR_DEGRADADA, label="Degradada")
            ax.bar(x + larg / 2 + 0.01, res, larg, color=COR_RESTAURADA, label="Restaurada")
            ax.axhline(metricas[(m, "original")][met], color=COR_REFERENCIA,
                       linestyle="--", linewidth=1.2, label="Original")
            ax.set_xticks(x, ["Ruído", "Borram.", "JPEG", "Escura"], fontsize=9)
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            ax.set_axisbelow(True)
            for lado in ("top", "right"):
                ax.spines[lado].set_visible(False)
            if lin == 0:
                ax.set_title(NOME_MODELO[m], fontsize=12)
            if col == 0:
                ax.set_ylabel(met, fontsize=11)
    alcas, rotulos = eixos[0, 0].get_legend_handles_labels()
    fig.legend(alcas, rotulos, loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / "robustez.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {FIGURAS / 'robustez.png'}")


def figura_exemplo(legendas, sub, sinal=+1, arquivo="exemplo_legendas.png", degradacao=None):
    """Escolhe a (imagem, degradação) em que a restauração mais aumentou o
    CIDEr médio dos três modelos (sinal=-1: mais diminuiu; degradacao restringe
    a busca a um tipo) e mostra as três versões com as legendas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from degradacoes import carregar_imagem, degradar, para_uint8
    from modelo_proposto import carregar_limiares, restaurar

    cider = defaultdict(dict)
    texto = defaultdict(dict)
    for l in legendas:
        cider[(int(l["id"]), l["condicao"])][l["modelo"]] = float(l["cider"])
        texto[(int(l["id"]), l["condicao"])][l["modelo"]] = l["legenda"]

    melhor, ganho_max = None, -np.inf
    for (i, c), v in cider.items():
        if c in DEGRADACOES and (degradacao is None or c == degradacao) \
                and (i, f"{c}+restaurada") in cider:
            ganho = sinal * (np.mean(list(cider[(i, f"{c}+restaurada")].values())) - np.mean(list(v.values())))
            if ganho > ganho_max:
                melhor, ganho_max = (i, c), ganho
    i, d = melhor
    item = next(it for it in sub["avaliacao"] if it["id"] == i)
    original = carregar_imagem(RAIZ / sub["pasta_imagens"] / item["arquivo"])
    g = degradar(original, d, semente=i)
    r, _, _ = restaurar(g, carregar_limiares())

    paineis = [("original", original), (d, g), (f"{d}+restaurada", r)]
    titulos = ["Original", NOME_DEG[d], f"{NOME_DEG[d]} + restauração"]
    fig, eixos = plt.subplots(1, 3, figsize=(12, 5.2))
    for ax, (cond, img), tit in zip(eixos, paineis, titulos):
        ax.imshow(para_uint8(img))
        ax.set_title(tit, fontsize=12)
        ax.axis("off")
        legenda = "\n".join(textwrap.fill(f"{NOME_MODELO[m]}: {texto[(i, cond)].get(m, '')}", 52)
                            for m in MODELOS)
        ax.text(0.0, -0.04, legenda, transform=ax.transAxes, va="top", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURAS / arquivo, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # versão para os slides: só as imagens, as legendas ficam no próprio slide
    fig, eixos = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, (cond, img), tit in zip(eixos, paineis, titulos):
        ax.imshow(para_uint8(img))
        ax.set_title(tit, fontsize=14)
        ax.axis("off")
    fig.tight_layout()
    FIG_SLIDES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_SLIDES / arquivo, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {FIGURAS / arquivo}  (imagem {i}, {d}, variação de CIDEr {sinal * ganho_max:+.2f})")


# ---------------------------------------------------------------------------
# Tabela da análise manual (depois de preenchida a planilha)
# ---------------------------------------------------------------------------

CATEGORIAS = [("correta", "Correta"), ("alucinacao", "Alucin."), ("objeto_trocado", "Obj. trocado"),
              ("atributo", "Atributo"), ("relacao", "Relação"), ("omissao", "Omissão")]


def tabela_erros():
    """Conta as categorias de erro por versão (original/degradada/restaurada) e modelo."""
    linhas = ler_csv("analise_manual.csv")
    feitas = [l for l in linhas if l["erro"].strip()]
    if not feitas:
        print("  analise_manual.csv ainda não foi preenchida; tabela de erros pulada")
        return
    if len(feitas) < len(linhas):
        print(f"  atenção: só {len(feitas)} de {len(linhas)} legendas classificadas")
    cont = defaultdict(lambda: defaultdict(int))
    for l in feitas:
        cont[(l["versao"], l["modelo"])][l["erro"]] += 1
    corpo = []
    for versao, nome in (("original", "Original"), ("degradada", "Degradada"), ("restaurada", "Restaurada")):
        blocos = []
        for m in MODELOS:
            c = cont[(versao, m)]
            blocos.append(f"{NOME_MODELO[m]} & " + " & ".join(str(c[k]) for k, _ in CATEGORIAS) + r" \\")
        corpo.append(rf"\multirow{{3}}{{*}}{{{nome}}} & " + blocos[0] + "\n"
                     + "\n".join(" & " + b for b in blocos[1:]))
    cab = " & ".join(rf"\textbf{{{t}}}" for _, t in CATEGORIAS)
    n_pares = len({(l["id"], l["degradacao"]) for l in linhas})
    salvar_tabela("tab_erros.tex", r"""\begin{table}[!ht]
\centering
\caption{Classificação manual das legendas de """ + str(n_pares) + r""" pares de imagem e degradação, por versão da imagem e modelo (número de legendas em cada categoria).}
\label{tab:erros}
\small
\begin{tabular}{|l|l|c|c|c|c|c|c|}
\hline
\textbf{Versão} & \textbf{Modelo} & """ + cab + r""" \\
\hline
""" + "\n\\hline\n".join(corpo) + r"""
\hline
\end{tabular}
\end{table}
""")
    for versao in ("original", "degradada", "restaurada"):
        tot = defaultdict(int)
        for m in MODELOS:
            for k, v in cont[(versao, m)].items():
                tot[k] += v
        print(f"    {versao:10s} " + "  ".join(f"{k}={tot[k]}" for k, _ in CATEGORIAS))


# ---------------------------------------------------------------------------
# Planilha para a análise manual de erros
# ---------------------------------------------------------------------------

def planilha_manual(legendas, sub, n_pares=20, semente=42):
    """Sorteia pares (imagem, degradação) e lista, para cada modelo, a legenda
    da imagem degradada e da restaurada, com espaço para classificar o erro."""
    refs = {it["id"]: it["legendas"][0] for it in sub["avaliacao"]}
    texto = {(int(l["id"]), l["modelo"], l["condicao"]): l["legenda"] for l in legendas}
    ids = sorted(refs)
    sorteador = random.Random(semente)
    pares = [(sorteador.choice(ids), sorteador.choice(DEGRADACOES)) for _ in range(n_pares)]

    with open(RES / "analise_manual.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "degradacao", "modelo", "versao", "legenda", "referencia", "erro"])
        for i, d in pares:
            for m in MODELOS:
                for versao, cond in (("original", "original"), ("degradada", d),
                                     ("restaurada", f"{d}+restaurada")):
                    w.writerow([i, d, m, versao, texto.get((i, m, cond), ""), refs[i], ""])
    print(f"  {RES / 'analise_manual.csv'}  ({n_pares} pares x 3 modelos x 3 versões)")


def main():
    sub = json.loads((RAIZ / "dados" / "subconjunto.json").read_text(encoding="utf-8"))
    metricas = {(r["modelo"], r["condicao"]): {k: float(v) for k, v in r.items()
                                               if k not in ("modelo", "condicao")}
                for r in ler_csv("metricas.csv")}
    legendas = ler_csv("legendas_avaliadas.csv")
    por_legenda = defaultdict(dict)
    for l in legendas:
        por_legenda[(l["modelo"], l["condicao"])][int(l["id"])] = {
            "cider": float(l["cider"]), "clipscore": float(l["clipscore"])}
    restauracao = ler_csv("restauracao.csv")

    print("Tabelas:")
    tabela_original(metricas)
    tabela_robustez(metricas, por_legenda)
    tabela_limiares()
    tabela_detector(restauracao)
    tabela_custo(restauracao)
    print("Figuras:")
    figura_robustez(metricas)
    figura_exemplo(legendas, sub)
    figura_exemplo(legendas, sub, sinal=-1, arquivo="exemplo_ruido.png", degradacao="ruido")
    print("Análise manual:")
    if (RES / "analise_manual.csv").exists():
        tabela_erros()          # não sobrescreve a planilha já sorteada/preenchida
    else:
        planilha_manual(legendas, sub)


if __name__ == "__main__":
    main()
