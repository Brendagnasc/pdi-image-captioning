"""
dados.py

Baixa as legendas de referência do MS COCO (val2017) e um subconjunto
de imagens, dividido em dois conjuntos disjuntos:

  - calibração: usado só para escolher os limiares do detector;
  - avaliação: usado para medir a qualidade das legendas.

Uso:
    python codigo/dados.py
    python codigo/dados.py --n-calibracao 100 --n-avaliacao 500 --semente 42
"""

import argparse
import json
import random
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import requests
from tqdm import tqdm

URL_ANOTACOES = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
URL_IMAGENS = "http://images.cocodataset.org/val2017/"
JSON_DENTRO_DO_ZIP = "annotations/captions_val2017.json"

RAIZ = Path(__file__).resolve().parent.parent   # pasta pdi-image-captioning/
PASTA_DADOS = RAIZ / "dados"


def baixar(url, destino, tentativas=3):
    """Baixa um arquivo para `destino`. Se ele já existir, não baixa de novo."""
    destino = Path(destino)
    if destino.exists():
        return destino
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".parcial")

    for tentativa in range(1, tentativas + 1):
        try:
            with requests.get(url, stream=True, timeout=60) as resposta:
                resposta.raise_for_status()
                total = int(resposta.headers.get("content-length", 0))
                with open(parcial, "wb") as arquivo, tqdm(
                    total=total, unit="B", unit_scale=True,
                    desc=destino.name, leave=False, disable=total < 5_000_000,
                ) as barra:
                    for bloco in resposta.iter_content(chunk_size=1 << 16):
                        arquivo.write(bloco)
                        barra.update(len(bloco))
            parcial.rename(destino)       # só vira arquivo "de verdade" se terminou
            return destino
        except requests.RequestException as erro:
            parcial.unlink(missing_ok=True)
            if tentativa == tentativas:
                raise
            print(f"  falha em {destino.name} ({erro}); tentando de novo...")
            time.sleep(2 * tentativa)


def carregar_legendas(pasta):
    """
    Retorna um dicionário {id_da_imagem: {"id", "arquivo", "legendas"}}.
    O COCO guarda imagens e legendas em listas separadas; aqui juntamos as duas.
    """
    caminho_json = pasta / "captions_val2017.json"
    if not caminho_json.exists():
        caminho_zip = baixar(URL_ANOTACOES, pasta / "annotations_trainval2017.zip")
        with zipfile.ZipFile(caminho_zip) as z:
            caminho_json.write_bytes(z.read(JSON_DENTRO_DO_ZIP))
        caminho_zip.unlink()          # o zip tem ~240 MB e só precisamos de um JSON

    coco = json.loads(caminho_json.read_text(encoding="utf-8"))

    legendas_por_imagem = defaultdict(list)
    for anotacao in coco["annotations"]:
        legendas_por_imagem[anotacao["image_id"]].append(anotacao["caption"].strip())

    return {
        img["id"]: {
            "id": img["id"],
            "arquivo": img["file_name"],
            "legendas": legendas_por_imagem[img["id"]],
        }
        for img in coco["images"]
    }


def sortear(imagens, n_calibracao, n_avaliacao, semente):
    """Sorteia imagens sem repetição e divide em calibração e avaliação."""
    ids = sorted(imagens)                 # ordem fixa: o sorteio não depende do JSON
    sorteador = random.Random(semente)    # mesma semente -> mesmas imagens sempre
    escolhidos = sorteador.sample(ids, n_calibracao + n_avaliacao)
    calibracao = [imagens[i] for i in escolhidos[:n_calibracao]]
    avaliacao = [imagens[i] for i in escolhidos[n_calibracao:]]
    return calibracao, avaliacao


def main():
    parser = argparse.ArgumentParser(description="Baixa o subconjunto do COCO val2017.")
    parser.add_argument("--n-calibracao", type=int, default=100)
    parser.add_argument("--n-avaliacao", type=int, default=500)
    parser.add_argument("--semente", type=int, default=42)
    args = parser.parse_args()

    pasta_coco = PASTA_DADOS / "coco_val2017"
    pasta_imagens = pasta_coco / "imagens"

    print("1/3 Carregando legendas de referência...")
    imagens = carregar_legendas(pasta_coco)
    print(f"    {len(imagens)} imagens no COCO val2017")

    print("2/3 Sorteando o subconjunto...")
    calibracao, avaliacao = sortear(imagens, args.n_calibracao, args.n_avaliacao, args.semente)

    print("3/3 Baixando imagens...")
    for item in tqdm(calibracao + avaliacao, unit="img"):
        baixar(URL_IMAGENS + item["arquivo"], pasta_imagens / item["arquivo"])

    subconjunto = {
        "semente": args.semente,
        "pasta_imagens": str(pasta_imagens.relative_to(RAIZ)),
        "calibracao": calibracao,
        "avaliacao": avaliacao,
    }
    saida = PASTA_DADOS / "subconjunto.json"
    saida.write_text(json.dumps(subconjunto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Pronto: {len(calibracao)} de calibração, {len(avaliacao)} de avaliação -> {saida}")


if __name__ == "__main__":
    main()
