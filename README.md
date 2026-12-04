# Restauração adaptativa de imagens degradadas para a geração automática de descrições

Projeto de pesquisa da disciplina BCC326 (Processamento Digital de Imagens), UFOP.

**Alunos:** Brenda Gabrielle Alves Nascimento (24.1.4011) e Pedro Henrique Gomes de Campos (24.1.4015)

Um detector baseado em medidas clássicas de PDI (nível de ruído, variância do Laplaciano,
intensidade de blocos JPEG e brilho médio) identifica a degradação presente na imagem e aplica
a restauração correspondente (*non-local means*, máscara de nitidez, filtro bilateral ou
correção gama) antes de enviá-la a um modelo de legendas pré-treinado (BLIP, GIT ou Florence-2),
sem alterar seus pesos. O pipeline é avaliado em 500 imagens do MS COCO val2017.

## Estrutura

```
texto/        artigo em LaTeX (main.tex + uma seção por arquivo, tabelas/ e figuras/ geradas)
slides/       apresentação em Beamer (10 minutos)
codigo/       scripts Python dos experimentos
resultados/   CSVs e JSON gerados pelos experimentos
dados/        subconjunto do COCO (baixado por codigo/dados.py, fora do git)
```

## Entregáveis

| Entregável    | Arquivo                                   |
|---------------|-------------------------------------------|
| Texto         | `texto/main.tex` (compilado em `texto/main.pdf`) |
| Apresentação  | `slides/apresentacao.tex` (compilado em `slides/apresentacao.pdf`) |
| Código fonte  | `codigo/` + `requirements.txt`            |

## Como compilar o texto e os slides

```bash
cd texto && latexmk -pdf main.tex
```

```bash
cd slides && latexmk -pdf apresentacao.tex
```

No Overleaf, envie o conteúdo da pasta `texto/` como projeto (as figuras e tabelas já estão
dentro dela). Os slides podem ser enviados como um segundo projeto, com a pasta `slides/`
inteira: ela tem as figuras (`slides/figuras/`) e uma cópia das referências
(`slides/referencias.bib`, igual a `texto/minePub.bib`).

## Como reproduzir os experimentos

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Ordem de execução (todos os scripts usam semente fixa):

| Passo | Comando | O que faz |
|-------|---------|-----------|
| 1 | `python codigo/dados.py` | baixa as legendas do COCO val2017 e sorteia 100 imagens de calibração e 500 de avaliação |
| 2 | `python codigo/degradacoes.py --exemplo` | gera a figura de exemplo das quatro degradações (`--imagem` e `--saida` geram a versão dos slides) |
| 3 | `python codigo/modelo_proposto.py --calibrar` | calibra os limiares do detector e grava `resultados/limiares.json` |
| 4 | `python codigo/legendar.py` | gera as 15 000 legendas (500 imagens × 10 versões × 3 modelos); requer GPU |
| 5 | `python codigo/avaliar.py` | calcula BLEU-4, ROUGE-L, CIDEr, CLIPScore e tempo |
| 6 | `python codigo/analise.py` | gera as tabelas e figuras do texto e dos slides e sorteia a planilha da análise manual |
| 7 | `python codigo/classificar_erros.py` | gera `resultados/classificacao.html` para revisar a classificação manual |
| 8 | `python codigo/figuras_slides.py` | gera os gráficos (PDF) e as miniaturas usados nos slides |

O passo 4 foi executado no Google Colab (GPU NVIDIA T4) com o notebook
`codigo/experimento_colab.ipynb`, que executa os passos 1, 4 e 5 e salva os resultados no Drive.
Com `python codigo/legendar.py --limite 5` é possível fazer um teste rápido com 5 imagens.

### Análise manual de erros

A planilha `resultados/analise_manual.csv` traz 20 pares (imagem, degradação) sorteados, com as
legendas dos três modelos nas versões original, degradada e restaurada, e a categoria de erro
de cada legenda. Para revisar ou alterar a classificação, abra `resultados/classificacao.html`
no navegador, ajuste os menus, clique em **Baixar planilha**, substitua o CSV e rode
`python codigo/analise.py` de novo para atualizar `texto/tabelas/tab_erros.tex`.
