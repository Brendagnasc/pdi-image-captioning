"""
legendar.py

Gera as legendas do experimento. Para cada imagem do conjunto de avaliação
são criadas 10 versões:

    original,   original+restaurada
    ruido,      ruido+restaurada
    borramento, borramento+restaurada
    jpeg,       jpeg+restaurada
    escuro,     escuro+restaurada

e cada versão é legendada pelos três modelos (BLIP, GIT e Florence-2).

Saídas (gravadas aos poucos, então dá para interromper e continuar):
    resultados/legendas.csv      id, modelo, condicao, legenda, tempo_ms
    resultados/restauracao.csv   decisões do detector e tempo de restauração

Uso:
    python codigo/legendar.py                    # experimento completo
    python codigo/legendar.py --limite 5         # teste rápido com 5 imagens
    python codigo/legendar.py --modelos blip git # só alguns modelos
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from degradacoes import carregar_imagem, degradar, para_pil
from modelo_proposto import carregar_limiares, restaurar

RAIZ = Path(__file__).resolve().parent.parent
PASTA_RESULTADOS = RAIZ / "resultados"

DEGRADACOES = ["original", "ruido", "borramento", "jpeg", "escuro"]
CONDICOES = [c for d in DEGRADACOES for c in (d, f"{d}+restaurada")]

# Decodificação determinística (gulosa): mesma imagem -> mesma legenda.
GERACAO = {"max_new_tokens": 30, "num_beams": 1, "do_sample": False}


# ---------------------------------------------------------------------------
# Modelos de legenda: todos têm o mesmo "formato" (lista de imagens -> lista
# de textos), então o resto do código não precisa saber qual é qual.
# ---------------------------------------------------------------------------

class Legendador:
    nome = ""

    def __init__(self, dispositivo):
        self.dispositivo = dispositivo

    @torch.inference_mode()
    def __call__(self, imagens):
        raise NotImplementedError


class BLIP(Legendador):
    nome = "blip"
    repositorio = "Salesforce/blip-image-captioning-base"

    def __init__(self, dispositivo):
        super().__init__(dispositivo)
        from transformers import BlipForConditionalGeneration, BlipProcessor
        self.processador = BlipProcessor.from_pretrained(self.repositorio)
        self.modelo = BlipForConditionalGeneration.from_pretrained(self.repositorio).to(dispositivo).eval()

    @torch.inference_mode()
    def __call__(self, imagens):
        entradas = self.processador(images=imagens, return_tensors="pt").to(self.dispositivo)
        saida = self.modelo.generate(**entradas, **GERACAO)
        return self.processador.batch_decode(saida, skip_special_tokens=True)


class GIT(Legendador):
    nome = "git"
    repositorio = "microsoft/git-base-coco"

    def __init__(self, dispositivo):
        super().__init__(dispositivo)
        from transformers import AutoModelForCausalLM, AutoProcessor
        self.processador = AutoProcessor.from_pretrained(self.repositorio)
        self.modelo = AutoModelForCausalLM.from_pretrained(self.repositorio).to(dispositivo).eval()

    @torch.inference_mode()
    def __call__(self, imagens):
        pixels = self.processador(images=imagens, return_tensors="pt").pixel_values.to(self.dispositivo)
        saida = self.modelo.generate(pixel_values=pixels, **GERACAO)
        return self.processador.batch_decode(saida, skip_special_tokens=True)


class Florence2(Legendador):
    nome = "florence2"
    repositorio = "florence-community/Florence-2-base-ft"   # versão nativa do transformers
    tarefa = "<CAPTION>"                                     # o "pedido" feito ao modelo

    def __init__(self, dispositivo):
        super().__init__(dispositivo)
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        self.processador = AutoProcessor.from_pretrained(self.repositorio)
        self.modelo = Florence2ForConditionalGeneration.from_pretrained(self.repositorio).to(dispositivo).eval()

    @torch.inference_mode()
    def __call__(self, imagens):
        entradas = self.processador(
            text=[self.tarefa] * len(imagens), images=imagens, return_tensors="pt"
        ).to(self.dispositivo)
        saida = self.modelo.generate(**entradas, **GERACAO)
        return self.processador.batch_decode(saida, skip_special_tokens=True)


MODELOS = {m.nome: m for m in (BLIP, GIT, Florence2)}


# ---------------------------------------------------------------------------
# Experimento
# ---------------------------------------------------------------------------

def sincronizar(dispositivo):
    """Na GPU o código roda de forma assíncrona; sem isso o tempo medido
    seria só o tempo de *mandar* o trabalho, não o de executá-lo."""
    if dispositivo.startswith("cuda"):
        torch.cuda.synchronize()


def gerar_versoes(item, pasta_imagens, limiares):
    """Cria as 10 versões de uma imagem e registra o que o detector fez."""
    original = carregar_imagem(pasta_imagens / item["arquivo"])
    versoes, registros = {}, []
    for deg in DEGRADACOES:
        g = degradar(original, deg, semente=item["id"])
        inicio = time.perf_counter()
        r, decisoes, medidas = restaurar(g, limiares)
        tempo_ms = (time.perf_counter() - inicio) * 1000
        versoes[deg] = para_pil(g)
        versoes[f"{deg}+restaurada"] = para_pil(r)
        registros.append({
            "id": item["id"], "condicao": deg,
            **{f"detectou_{k}": int(v) for k, v in decisoes.items()},   # 0 ou 1
            **{f"medida_{k}": round(v, 6) for k, v in medidas.items()},
            "tempo_restauracao_ms": round(tempo_ms, 2),
        })
    return versoes, registros


def ja_feitos(caminho, modelos):
    """Ids de imagens que já têm todas as legendas no CSV (para continuar)."""
    if not caminho.exists():
        return set()
    contagem = {}
    with open(caminho, encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            if linha["modelo"] in modelos:
                contagem[linha["id"]] = contagem.get(linha["id"], 0) + 1
    esperado = len(modelos) * len(CONDICOES)
    return {int(i) for i, n in contagem.items() if n == esperado}


def abrir_csv(caminho, campos):
    novo = not caminho.exists()
    arquivo = open(caminho, "a", newline="", encoding="utf-8")
    escritor = csv.DictWriter(arquivo, fieldnames=campos)
    if novo:
        escritor.writeheader()
    return arquivo, escritor


def main():
    parser = argparse.ArgumentParser(description="Gera as legendas do experimento.")
    parser.add_argument("--modelos", nargs="+", default=list(MODELOS), choices=list(MODELOS))
    parser.add_argument("--limite", type=int, default=None, help="usa só as N primeiras imagens")
    parser.add_argument("--lote", type=int, default=10, help="imagens por chamada ao modelo")
    args = parser.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dispositivo}")

    sub = json.loads((RAIZ / "dados" / "subconjunto.json").read_text(encoding="utf-8"))
    itens = sub["avaliacao"][: args.limite]
    pasta_imagens = RAIZ / sub["pasta_imagens"]
    limiares = carregar_limiares()

    PASTA_RESULTADOS.mkdir(exist_ok=True)
    arq_leg = PASTA_RESULTADOS / "legendas.csv"
    feitos = ja_feitos(arq_leg, args.modelos)
    pendentes = [it for it in itens if it["id"] not in feitos]
    print(f"{len(itens) - len(pendentes)} imagens já feitas, {len(pendentes)} pendentes")
    if not pendentes:
        return

    print("Carregando modelos...")
    modelos = [MODELOS[nome](dispositivo) for nome in args.modelos]

    f_leg, w_leg = abrir_csv(arq_leg, ["id", "modelo", "condicao", "legenda", "tempo_ms"])
    f_res, w_res = None, None
    arq_res = PASTA_RESULTADOS / "restauracao.csv"
    restauradas = set()           # ids que já estão no restauracao.csv (rodando um modelo por vez)
    if arq_res.exists():
        with open(arq_res, encoding="utf-8") as f:
            restauradas = {int(l["id"]) for l in csv.DictReader(f)}

    try:
        for item in tqdm(pendentes, unit="img"):
            versoes, registros = gerar_versoes(item, pasta_imagens, limiares)
            nomes, imagens = list(versoes), list(versoes.values())

            linhas = []
            for modelo in modelos:
                for i in range(0, len(imagens), args.lote):
                    lote = imagens[i:i + args.lote]
                    sincronizar(dispositivo)
                    inicio = time.perf_counter()
                    textos = modelo(lote)
                    sincronizar(dispositivo)
                    tempo_ms = (time.perf_counter() - inicio) * 1000 / len(lote)
                    for cond, texto in zip(nomes[i:i + args.lote], textos):
                        linhas.append({"id": item["id"], "modelo": modelo.nome, "condicao": cond,
                                       "legenda": texto.strip(), "tempo_ms": round(tempo_ms, 2)})

            # Só grava quando a imagem inteira terminou: se o programa cair no
            # meio, nenhuma imagem fica pela metade nos arquivos.
            if f_res is None:
                f_res, w_res = abrir_csv(arq_res, list(registros[0]))
            w_leg.writerows(linhas)
            if item["id"] not in restauradas:
                w_res.writerows(registros)
            f_leg.flush()
            f_res.flush()
    finally:
        f_leg.close()
        if f_res:
            f_res.close()
    print(f"Legendas em {arq_leg}")


if __name__ == "__main__":
    main()
