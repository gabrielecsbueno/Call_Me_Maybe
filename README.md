<div align="center">

# 📞 Call Me Maybe

### Implementação de *function calling* guiada por LLM com decodificação restringida, garantindo JSON 100% válido por construção

<br>

<img src="https://skillicons.dev/icons?i=python" height="48" alt="Python">&nbsp;&nbsp;<img src="https://cdn.simpleicons.org/huggingface/FFD21E" height="44" alt="LLM - Hugging Face">

![Funções](https://img.shields.io/badge/fun%C3%A7%C3%B5es-5-brightgreen?style=flat-square)
![Perguntas](https://img.shields.io/badge/perguntas-11-blue?style=flat-square)
![Modelo](https://img.shields.io/badge/modelo-Qwen3--0.6B-ff6f00?style=flat-square&logo=huggingface&logoColor=white)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-gerenciador-DE5FE9?style=flat-square&logo=uv&logoColor=white)


**Português** · [English](README.en.md) · [Español](README.es.md)

</div>

---

## 📌 Descrição

O projeto `Call_Me_Maybe` é uma implementação de **function calling** guiada por LLM: dado um conjunto de funções disponíveis e uma pergunta em linguagem natural, o programa decide qual função corresponde e gera os argumentos corretos, devolvendo o resultado como um objeto JSON válido.

O desafio central é que os LLM pequenos (este projeto usa Qwen3-0.6B) não são confiáveis gerando saídas estruturadas apenas com prompting. Este projeto resolve isso com **decodificação restringida** (*constrained decoding*), garantindo JSON 100% válido por construção, não por probabilidade.

**Linguagem:** Python

---

## ⚙️ O algoritmo

A geração não confia que o LLM "escolha" produzir JSON válido por conta própria. Em vez disso, o texto é construído token por token e, em cada passo, se restringe quais tokens o modelo pode escolher — daí o nome *decodificação restringida* (constrained decoding).

### 🔄 Mecânica básica

*`generate_tokens` em `decoder.py`.*

- em cada iteração se pedem ao modelo os logits para o próximo token dada a sequência acumulada;
- se coloca `-inf` em todo id que não seja válido nesse ponto (segundo a função de validação do campo que está sendo gerado);
- se escolhe o token de maior logit restante (`argmax`, sem sampling — determinístico, e suficiente porque já só restam opções válidas);
- se decodifica esse id para texto;
- e se verifica se esse token é o sinal de que o campo terminou.

### 🧱 Construção campo por campo

O JSON de saída não é gerado de uma só vez. As partes fixas do template (`{"prompt": `, `"name": "`, `, "parameters": {`, vírgulas, chaves de fechamento) são injetadas diretamente como texto conhecido, tokenizado normalmente. Só as partes variáveis passam pelo loop restringido:

- **Nome de função** — o conjunto de nomes válidos é finito e conhecido de antemão (vem de `functions_definition.json`). Um token é válido se, somado ao já gerado, continua sendo prefixo de pelo menos um nome real. A geração para quando o texto acumulado já é exatamente igual a um nome completo — o modelo "confirma" com um token extra que é descartado, sem contar como parte do nome.

- **Número** — são válidos os dígitos, o ponto e o sinal negativo, respeitando o que já foi gerado (não se permite um segundo ponto decimal, nem um sinal que não esteja no início). A geração para quando o modelo escolhe o delimitador esperado em seguida no template (`,` ou `}`), que também não é contado como parte do valor.

- **Strings** — são válidos todos os tokens que não contenham aspas sem escape, barra invertida nem caracteres de controle — a aspa de fechamento em si também é um token válido, e é o sinal de parada.

- **Booleano** — são válidos os tokens `"true"` ou `"false"`. A geração para quando o texto coincide exatamente com um dos dois valores.

---

## 🧩 Decisões de design

Cada pergunta passa pelas mesmas etapas independentes e na mesma ordem, então organizar o processo como um pipeline facilita raciocinar sobre cada passo separadamente e detectar em que ponto algo falha.

### 🚿 Pipeline

1. carregar funções e perguntas desde JSON
2. construir um prompt por pergunta
3. tokenizar
4. gerar cada resposta com decodificação restringida
5. combinar e salvar os resultados.

### 📦 Módulos

| Módulo | Responsabilidade |
| :--- | :--- |
| `models.py` | contrato de dados, Pydantic |
| `loader.py` | I/O e validação |
| `decoder.py` | motor de decodificação restringida |
| `generator.py` | orquestra o pipeline |
| `__main__.py` | CLI |

### 🧭 Outras decisões

- Validação com Pydantic ao carregar os dados, não dicts soltos no código.

- Geração incremental campo por campo, em vez de gerar tudo e validar depois — assim o JSON é válido por construção.

- `try/except` específico em cada operação de arquivo, com uma captura geral em `main()` para que nenhuma exceção chegue a quebrar o programa.

---

## 📊 Análise de desempenho

Ao restringir os tokens válidos em cada passo, a estrutura do JSON de saída é válida por construção — não depende de que o modelo "acerte" o formato. O que segue sem garantia é a correção semântica (escolher a função correta, os valores corretos): isso depende de quão bem o modelo entende a pergunta, e com um modelo tão pequeno como Qwen3-0.6B pode falhar em casos ambíguos ou com conteúdo de texto livre mais longo ou complexo.

---

## 🧨 Desafios encontrados

O principal desafio foi o próprio algoritmo: para torná-lo mais rápido seria necessário codificar de antemão cada token do vocabulário do LLM, em vez de recalcular o filtro sobre milhares de tokens em cada passo da geração.

---

## 🧪 Estratégia de testes

A validação foi manual: rodar o pipeline completo (`uv run python -m src`) contra os dados reais (`functions_definition.json` + `function_calling_tests.json`, 11 perguntas) e inspecionar a saída.

---

## ▶️ Exemplos de uso

```bash
uv run python -m src
```

Com os dados de exemplo (`data/input/`), a saída (`data/output/function_calling_results.json`) inclui resultados como:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}
{"prompt": "Greet shrek", "name": "fn_greet", "parameters": {"name": "shrek"}}
{"prompt": "Reverse the string 'hello'", "name": "fn_reverse_string", "parameters": {"s": "hello"}}
```

Para usar outros arquivos:

```bash
uv run python -m src --functions_definition <caminho/funcoes.json> --input <caminho/perguntas.json> --output <caminho/saida.json>
```

---

## 🏗️ Estrutura do projeto

```bash
call_me_maybe/
│
├── data/
│   ├── input/
│   │   ├── functions_definition.json
│   │   └── function_calling_tests.json
│   └── output/              # gerado pelo programa
│
├── src/
│   ├── __init__.py
│   ├── __main__.py          # ponto de entrada: lê argumentos e chama main()
│   ├── models.py            # modelos Pydantic
│   ├── loader.py            # carrega os JSON de entrada
│   ├── decoder.py           # decodificação restringida
│   └── generator.py         # pipeline de geração
│
├── llm_sdk/                 # pacote do LLM
│   ├── llm_sdk/
│   │   └── __init__.py
│   ├── pyproject.toml
│   └── uv.lock
│
├── pyproject.toml
├── uv.lock
├── Makefile
├── .gitignore
│
├── README.md                # Português
├── README.en.md             # English
└── README.es.md             # Español
```

---

## 💻 Instruções

### 📋 Requisitos

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

### 📥 Instalação

```bash
make install
```

Ou:

```bash
uv sync
```

### 🚀 Execução

```bash
make run
```

Ou:

```bash
uv run python -m src
```

Por padrão usa `data/input/functions_definition.json` e `data/input/function_calling_tests.json`, e salva o resultado em `data/output/function_calling_results.json`. É possível indicar outros arquivos:

```bash
uv run python -m src --functions_definition <caminho> --input <caminho> --output <caminho>
```

### 🔧 Outros comandos do Makefile

| Comando | Descrição |
| :--- | :--- |
| `make debug` | roda o programa com o depurador `pdb` |
| `make clean` | apaga `__pycache__`, `.mypy_cache` e `.venv` |
| `make lint` | roda `flake8` e `mypy` |

---

## 📚 Recursos

### 🔗 Documentação e links úteis

- [Entendendo CLI](https://www.alura.com.br/artigos/cli-interface-linha-comandos)
- [Como criar uma CLI em Python](https://ellibrodepython.com/python-argparse)
- [Python e argparse](https://www.youtube.com/watch?v=Ad6934NXn4A)
- [Modulo Argparse - Doc](https://www.w3schools.com/python/ref_module_argparse.asp)
- [Argparse - Documentacao](https://docs.python.org/3/library/argparse.html)
- [Arquivos JSON](https://www.alura.com.br/artigos/o-que-e-json?srsltid=AfmBOoqAoGmQtrxUNs663GWthkX40rX66oY9JYEo9bswtxR38cNHK2na)
- [UV Python](https://hub.asimov.academy/blog/uv-python/)
- [O que e LLM e como funciona](https://www.ibm.com/br-pt/think/topics/large-language-models?regionCode=br&languageCode=pt&cm-history=br-pt)
- [Aprendizado Autossupervisionado](https://www.ibm.com/br-pt/think/topics/self-supervised-learning?regionCode=br&languageCode=pt&cm-history=br-pt)
- [Documentacao da Qwen3-0.6 da HuggingFace](https://huggingface.co/Qwen/Qwen3-0.6B)

---

<div align="center">

### ✨ Nota

JSON válido por construção, não por probabilidade.


![Qwen3](https://img.shields.io/badge/Qwen3--0.6B-constrained_decoding-000000?style=for-the-badge&logo=huggingface&logoColor=white)

</div>
