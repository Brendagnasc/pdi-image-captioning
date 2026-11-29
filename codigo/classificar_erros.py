"""
classificar_erros.py

Gera uma página HTML para a classificação manual dos erros das legendas.
Para cada par (imagem, degradação) sorteado em resultados/analise_manual.csv,
a página mostra as versões original, degradada e restaurada, as legendas dos
três modelos e um menu com as categorias de erro. O botão "Baixar planilha"
salva o CSV preenchido.

Uso:
    python codigo/classificar_erros.py
    explorer.exe resultados/classificacao.html      (abre no navegador do Windows)
"""

import base64
import csv
import html
import io
import json
from collections import OrderedDict
from pathlib import Path

from PIL import Image

from degradacoes import NOMES, carregar_imagem, degradar, para_uint8
from modelo_proposto import carregar_limiares, restaurar

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"

CATEGORIAS = [
    ("", "escolha..."),
    ("correta", "Correta"),
    ("alucinacao", "Objeto inexistente (alucinação)"),
    ("objeto_trocado", "Objeto trocado"),
    ("atributo", "Atributo incorreto"),
    ("relacao", "Ação ou relação incorreta"),
    ("omissao", "Omissão do elemento principal"),
]
NOME_MODELO = {"blip": "BLIP", "git": "GIT", "florence2": "Florence-2"}
NOME_VERSAO = {"original": "Original", "degradada": "Degradada", "restaurada": "Restaurada"}


def miniatura(img, largura=360):
    """Imagem float [0,1] -> JPEG pequeno em base64, para embutir no HTML."""
    pil = Image.fromarray(para_uint8(img))
    pil.thumbnail((largura, largura * 2))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def main():
    sub = json.loads((RAIZ / "dados" / "subconjunto.json").read_text(encoding="utf-8"))
    itens = {it["id"]: it for it in sub["avaliacao"]}
    limiares = carregar_limiares()

    with open(RES / "analise_manual.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))

    pares = OrderedDict()                       # (id, degradação) -> linhas na ordem
    for k, l in enumerate(linhas):
        pares.setdefault((int(l["id"]), l["degradacao"]), []).append((k, l))

    cartoes = []
    for n, ((i, d), grupo) in enumerate(pares.items(), start=1):
        original = carregar_imagem(RAIZ / sub["pasta_imagens"] / itens[i]["arquivo"])
        g = degradar(original, d, semente=i)
        r, _, _ = restaurar(g, limiares)
        imagens = {"original": original, "degradada": g, "restaurada": r}

        colunas = []
        for versao in ("original", "degradada", "restaurada"):
            itens_leg = []
            for k, l in grupo:
                if l["versao"] != versao:
                    continue
                opcoes = "".join(
                    f'<option value="{v}"{" selected" if v == l["erro"] else ""}>{t}</option>'
                    for v, t in CATEGORIAS)
                itens_leg.append(
                    f'<div class="leg"><b>{NOME_MODELO[l["modelo"]]}:</b> {html.escape(l["legenda"])}'
                    f'<select data-linha="{k}">{opcoes}</select></div>')
            colunas.append(
                f'<div class="col"><div class="tit">{NOME_VERSAO[versao]}</div>'
                f'<img src="data:image/jpeg;base64,{miniatura(imagens[versao])}">'
                + "".join(itens_leg) + "</div>")

        refs = "".join(f"<li>{html.escape(t)}</li>" for t in itens[i]["legendas"])
        cartoes.append(
            f'<section><h2>{n}. Imagem {i} · {NOMES[d]}</h2>'
            f'<div class="linha">{"".join(colunas)}</div>'
            f'<details><summary>Legendas humanas de referência</summary><ul>{refs}</ul></details></section>')

    pagina = PAGINA.replace("{{CARTOES}}", "\n".join(cartoes)) \
                   .replace("{{DADOS}}", json.dumps(linhas, ensure_ascii=False)) \
                   .replace("{{TOTAL}}", str(len(linhas)))
    saida = RES / "classificacao.html"
    saida.write_text(pagina, encoding="utf-8")
    print(f"Página gerada: {saida}  ({len(pares)} pares, {len(linhas)} legendas)")


PAGINA = """<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<title>Classificação manual de erros</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; background: #f6f6f6; color: #191919; }
  header { position: sticky; top: 0; background: #fff; padding: 12px 24px; border-bottom: 1px solid #ddd;
           display: flex; gap: 16px; align-items: center; z-index: 1; }
  header button { padding: 8px 16px; font-size: 15px; cursor: pointer; }
  main { padding: 16px 24px; max-width: 1200px; margin: auto; }
  section { background: #fff; border-radius: 8px; padding: 12px 16px; margin-bottom: 16px; }
  h2 { font-size: 17px; margin: 4px 0 10px; }
  .linha { display: flex; gap: 16px; }
  .col { flex: 1; min-width: 0; }
  .tit { font-weight: 600; margin-bottom: 4px; }
  img { width: 100%; border-radius: 4px; }
  .leg { font-size: 14px; margin: 6px 0; }
  select { display: block; margin-top: 2px; width: 100%; padding: 3px; }
  select.vazio { border: 2px solid #f47230; }
  details { margin-top: 8px; font-size: 14px; color: #555; }
  #guia { font-size: 13px; color: #444; }
</style></head>
<body>
<header>
  <b>Classificação de erros</b>
  <span id="progresso"></span>
  <button onclick="baixar()">Baixar planilha</button>
  <span id="guia">Classifique cada legenda comparando com a <b>imagem original</b>. Um erro por legenda: o mais grave
  (alucinação &gt; objeto trocado &gt; relação &gt; atributo &gt; omissão).</span>
</header>
<main>
{{CARTOES}}
</main>
<script>
const linhas = {{DADOS}};
const selects = document.querySelectorAll("select");
function atualizar() {
  let feitos = 0;
  selects.forEach(s => {
    linhas[s.dataset.linha].erro = s.value;
    s.classList.toggle("vazio", !s.value);
    if (s.value) feitos++;
  });
  document.getElementById("progresso").textContent = feitos + " de {{TOTAL}} classificadas";
}
selects.forEach(s => s.addEventListener("change", atualizar));
atualizar();
function baixar() {
  const campos = Object.keys(linhas[0]);
  const esc = v => '"' + String(v).replace(/"/g, '""') + '"';
  const csv = [campos.join(",")].concat(linhas.map(l => campos.map(c => esc(l[c])).join(","))).join("\\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv;charset=utf-8"}));
  a.download = "analise_manual.csv";
  a.click();
}
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
