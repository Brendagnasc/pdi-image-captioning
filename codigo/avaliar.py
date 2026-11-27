"""
avaliar.py

Calcula as métricas de cada combinação (modelo, condição) a partir de
resultados/legendas.csv:

  - BLEU-4, ROUGE-L e CIDEr: comparam a legenda gerada com as ~5 legendas
    humanas de referência do COCO (pacote pycocoevalcap);
  - CLIPScore: mede a compatibilidade entre a legenda e a imagem ORIGINAL,
    sem usar referências (Hessel et al., 2021);
  - tempo médio de geração por imagem.

Saídas:
    resultados/metricas.csv            uma linha por (modelo, condição)
    resultados/legendas_avaliadas.csv  uma linha por legenda, com CIDEr e
                                       CLIPScore individuais (para a análise
                                       de erros e testes estatísticos)

Uso:
    python codigo/avaliar.py
    python codigo/avaliar.py --sem-clip      # pula o CLIPScore
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.rouge.rouge import Rouge

RAIZ = Path(__file__).resolve().parent.parent
PASTA_RESULTADOS = RAIZ / "resultados"
CLIP_REPOSITORIO = "openai/clip-vit-base-patch32"
CLIP_PESO = 2.5            # w do CLIPScore: 2,5 * max(cos, 0)
ORDEM = [c for d in ["original", "ruido", "borramento", "jpeg", "escuro"]
         for c in (d, f"{d}+restaurada")]


def tokenizar(texto):
    """Minúsculas, sem pontuação, palavras separadas por um espaço.
    (O pycocoevalcap original usa um tokenizador em Java; esta versão
    simplificada evita essa dependência e é aplicada igualmente a todos.)"""
    texto = re.sub(r"[^a-z0-9 ]", " ", texto.lower())
    return " ".join(texto.split())


def metricas_referencia(referencias, geradas):
    """referencias: {id: [ref1, ref2, ...]}, geradas: {id: legenda}.
    Retorna as médias e o CIDEr de cada imagem."""
    gts = {i: [tokenizar(r) for r in referencias[i]] for i in geradas}
    res = {i: [tokenizar(geradas[i])] for i in geradas}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    rouge, _ = Rouge().compute_score(gts, res)
    cider, cider_por_imagem = Cider().compute_score(gts, res)
    ids = list(gts)            # o Cider devolve os valores nessa mesma ordem
    return (
        {"BLEU-4": bleu[3], "ROUGE-L": rouge, "CIDEr": cider},
        dict(zip(ids, np.asarray(cider_por_imagem).tolist())),
    )


class CLIPScore:
    """CLIPScore(imagem, legenda) = 2,5 * max(cos(E_imagem, E_legenda), 0)."""

    def __init__(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
        self.processador = CLIPProcessor.from_pretrained(CLIP_REPOSITORIO)
        self.modelo = CLIPModel.from_pretrained(CLIP_REPOSITORIO).to(self.dispositivo).eval()

    @staticmethod
    def _vetor(saida):
        # Versões antigas do transformers devolvem o tensor direto;
        # as novas devolvem um objeto com o vetor em `pooler_output`.
        return saida if hasattr(saida, "norm") else saida.pooler_output

    def imagens(self, lista_pil, lote=32):
        vetores = []
        with self.torch.inference_mode():
            for i in range(0, len(lista_pil), lote):
                ent = self.processador(images=lista_pil[i:i + lote], return_tensors="pt").to(self.dispositivo)
                v = self._vetor(self.modelo.get_image_features(**ent))
                vetores.append(v / v.norm(dim=-1, keepdim=True))
        return self.torch.cat(vetores)

    def textos(self, lista_txt, lote=128):
        vetores = []
        with self.torch.inference_mode():
            for i in range(0, len(lista_txt), lote):
                ent = self.processador(text=lista_txt[i:i + lote], padding=True, truncation=True,
                                       return_tensors="pt").to(self.dispositivo)
                v = self._vetor(self.modelo.get_text_features(**ent))
                vetores.append(v / v.norm(dim=-1, keepdim=True))
        return self.torch.cat(vetores)


def calcular_clipscore(linhas, sub):
    """Adiciona a coluna 'clipscore' em cada linha (sempre contra a imagem original)."""
    from degradacoes import carregar_imagem, para_pil
    clip = CLIPScore()
    pasta = RAIZ / sub["pasta_imagens"]
    arquivo_por_id = {it["id"]: it["arquivo"] for it in sub["avaliacao"]}

    ids = sorted({int(l["id"]) for l in linhas})
    print(f"CLIPScore: codificando {len(ids)} imagens originais...")
    img_vet = clip.imagens([para_pil(carregar_imagem(pasta / arquivo_por_id[i])) for i in ids])
    posicao = {i: k for k, i in enumerate(ids)}

    print(f"CLIPScore: codificando {len(linhas)} legendas...")
    txt_vet = clip.textos([l["legenda"] for l in linhas])
    indices = clip.torch.tensor([posicao[int(l["id"])] for l in linhas], device=txt_vet.device)
    cos = (img_vet[indices] * txt_vet).sum(dim=-1)
    escores = (CLIP_PESO * cos.clamp(min=0)).cpu().numpy()
    for linha, escore in zip(linhas, escores):
        linha["clipscore"] = float(escore)


def main():
    parser = argparse.ArgumentParser(description="Calcula as métricas do experimento.")
    parser.add_argument("--sem-clip", action="store_true", help="não calcula o CLIPScore")
    args = parser.parse_args()

    sub = json.loads((RAIZ / "dados" / "subconjunto.json").read_text(encoding="utf-8"))
    referencias = {it["id"]: it["legendas"] for it in sub["avaliacao"]}

    with open(PASTA_RESULTADOS / "legendas.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    print(f"{len(linhas)} legendas lidas")

    if not args.sem_clip:
        calcular_clipscore(linhas, sub)

    grupos = defaultdict(list)                      # (modelo, condição) -> linhas
    for l in linhas:
        grupos[(l["modelo"], l["condicao"])].append(l)

    resumo = []
    for (modelo, condicao), grupo in sorted(grupos.items(), key=lambda kv: (kv[0][0], ORDEM.index(kv[0][1]))):
        geradas = {int(l["id"]): l["legenda"] for l in grupo}
        medias, cider_img = metricas_referencia(referencias, geradas)
        for l in grupo:
            l["cider"] = cider_img[int(l["id"])]
        linha = {"modelo": modelo, "condicao": condicao, "n": len(grupo), **medias}
        if not args.sem_clip:
            linha["CLIPScore"] = float(np.mean([l["clipscore"] for l in grupo]))
        linha["tempo_ms"] = float(np.mean([float(l["tempo_ms"]) for l in grupo]))
        resumo.append(linha)

    with open(PASTA_RESULTADOS / "metricas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(resumo[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in resumo)

    with open(PASTA_RESULTADOS / "legendas_avaliadas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    # Tabela rápida no terminal: CIDEr por modelo e condição.
    modelos = sorted({r["modelo"] for r in resumo})
    condicoes = list(dict.fromkeys(r["condicao"] for r in resumo))
    valor = {(r["modelo"], r["condicao"]): r["CIDEr"] for r in resumo}
    print("\nCIDEr:")
    print(f"{'':24s}" + "".join(f"{m:>11s}" for m in modelos))
    for c in condicoes:
        print(f"{c:24s}" + "".join(f"{valor.get((m, c), float('nan')):11.3f}" for m in modelos))
    print(f"\nMétricas em {PASTA_RESULTADOS / 'metricas.csv'}")


if __name__ == "__main__":
    main()
