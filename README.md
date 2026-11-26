# Image Captioning: revisão bibliográfica e avaliação experimental

Projeto de pesquisa da disciplina BCC326 (Processamento Digital de Imagens), UFOP.

**Alunos:** Brenda Gabrielle Alves Nascimento (24.1.4011) e Pedro Henrique Gomes de Campos (24.1.4015)

## Estrutura

```
texto/      artigo em LaTeX (main.tex + uma seção por arquivo)
codigo/     scripts Python dos experimentos
resultados/ tabelas (CSV) e figuras geradas pelos experimentos
slides/     apresentação
```

## Como compilar o texto

```bash
cd texto
latexmk -pdf main.tex
```

No Overleaf, basta enviar o conteúdo da pasta `texto/` como projeto.
