<div align="center">

# 📞 Call Me Maybe

### LLM-guided *function calling* with constrained decoding, guaranteeing 100% valid JSON by construction

<br>

<img src="https://skillicons.dev/icons?i=python" height="48" alt="Python">&nbsp;&nbsp;<img src="https://cdn.simpleicons.org/huggingface/FFD21E" height="44" alt="LLM - Hugging Face">

![Functions](https://img.shields.io/badge/functions-5-brightgreen?style=flat-square)
![Prompts](https://img.shields.io/badge/prompts-11-blue?style=flat-square)
![Model](https://img.shields.io/badge/model-Qwen3--0.6B-ff6f00?style=flat-square&logo=huggingface&logoColor=white)
![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?style=flat-square&logo=uv&logoColor=white)


[Português](README.md) · **English** · [Español](README.es.md)

</div>

---

## 📌 Description

The `Call_Me_Maybe` project is an LLM-guided implementation of **function calling**: given a set of available functions and a question in natural language, the program decides which function matches and generates the correct arguments, returning the result as a valid JSON object.

The core challenge is that small LLMs (this project uses Qwen3-0.6B) are not reliable at generating structured output with prompting alone. This project solves that with **constrained decoding**, guaranteeing 100% valid JSON by construction, not by probability.

**Language:** Python

---

## ⚙️ The algorithm

Generation does not trust the LLM to "choose" to produce valid JSON on its own. Instead, the text is built token by token and, at each step, which tokens the model may choose is restricted — hence the name *constrained decoding*.

### 🔄 Basic mechanics

*`generate_tokens` in `decoder.py`.*

- at each iteration the model is asked for the logits of the next token given the accumulated sequence;
- `-inf` is set on every id that is not valid at that point (according to the validation function of the field being generated);
- the token with the highest remaining logit is chosen (`argmax`, no sampling — deterministic, and sufficient because only valid options are left);
- that id is decoded to text;
- and it is checked whether that token is the signal that the field is finished.

### 🧱 Field-by-field construction

The output JSON is not generated all at once. The fixed parts of the template (`{"prompt": `, `"name": "`, `, "parameters": {`, commas, closing braces) are injected directly as known text, tokenized normally. Only the variable parts go through the constrained loop:

- **Function name** — the set of valid names is finite and known in advance (it comes from `functions_definition.json`). A token is valid if, added to what has already been generated, it is still a prefix of at least one real name. Generation stops when the accumulated text is already exactly equal to a complete name — the model "confirms" with an extra token that is discarded, without counting as part of the name.

- **Number** — digits, the decimal point and the negative sign are valid, respecting what has already been generated (a second decimal point is not allowed, nor a sign that is not at the beginning). Generation stops when the model chooses the delimiter expected next in the template (`,` or `}`), which is also not counted as part of the value.

- **Strings** — every token that contains no unescaped quote, backslash or control character is valid — the closing quote itself is also a valid token, and it is the stop signal.

- **Boolean** — the tokens `"true"` and `"false"` are valid. Generation stops when the text matches exactly one of the two values.

---

## 🧩 Design decisions

Every question goes through the same independent stages and in the same order, so organizing the process as a pipeline makes it easier to reason about each step separately and to spot where something fails.

### 🚿 Pipeline

1. load functions and questions from JSON
2. build one prompt per question
3. tokenize
4. generate each answer with constrained decoding
5. combine and save the results.

### 📦 Modules

| Module | Responsibility |
| :--- | :--- |
| `models.py` | data contract, Pydantic |
| `loader.py` | I/O and validation |
| `decoder.py` | constrained decoding engine |
| `generator.py` | orchestrates the pipeline |
| `__main__.py` | CLI |

### 🧭 Other decisions

- Validation with Pydantic when loading the data, not loose dicts in the code.

- Incremental field-by-field generation, instead of generating everything and validating afterwards — this way the JSON is valid by construction.

- Specific `try/except` on each file operation, with a general catch in `main()` so that no exception ever breaks the program.

---

## 📊 Performance analysis

By restricting the valid tokens at each step, the structure of the output JSON is valid by construction — it does not depend on the model "getting" the format right. What remains without a guarantee is semantic correctness (choosing the right function, the right values): that depends on how well the model understands the question, and with a model as small as Qwen3-0.6B it can fail on ambiguous cases or with longer or more complex free-text content.

---

## 🧨 Challenges encountered

The main challenge was the algorithm itself: to make it faster it would be necessary to encode every token of the LLM's vocabulary in advance, instead of recomputing the filter over thousands of tokens at each generation step.

---

## 🧪 Testing strategy

Validation was manual: running the full pipeline (`uv run python -m src`) against the real data (`functions_definition.json` + `function_calling_tests.json`, 11 questions) and inspecting the output.

---

## ▶️ Usage examples

```bash
uv run python -m src
```

With the sample data (`data/input/`), the output (`data/output/function_calling_results.json`) includes results such as:

```json
{"prompt": "What is the sum of 2 and 3?", "name": "fn_add_numbers", "parameters": {"a": 2, "b": 3}}
{"prompt": "Greet shrek", "name": "fn_greet", "parameters": {"name": "shrek"}}
{"prompt": "Reverse the string 'hello'", "name": "fn_reverse_string", "parameters": {"s": "hello"}}
```

To use other files:

```bash
uv run python -m src --functions_definition <path/functions.json> --input <path/questions.json> --output <path/output.json>
```

---

## 🏗️ Project structure

```bash
call_me_maybe/
│
├── data/
│   ├── input/
│   │   ├── functions_definition.json
│   │   └── function_calling_tests.json
│   └── output/              # generated by the program
│
├── src/
│   ├── __init__.py
│   ├── __main__.py          # entry point: reads arguments and calls main()
│   ├── models.py            # Pydantic models
│   ├── loader.py            # loads the input JSON files
│   ├── decoder.py           # constrained decoding
│   └── generator.py         # generation pipeline
│
├── llm_sdk/                 # LLM package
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

## 💻 Instructions

### 📋 Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

### 📥 Installation

```bash
make install
```

Or:

```bash
uv sync
```

### 🚀 Running

```bash
make run
```

Or:

```bash
uv run python -m src
```

By default it uses `data/input/functions_definition.json` and `data/input/function_calling_tests.json`, and saves the result to `data/output/function_calling_results.json`. Other files can be given:

```bash
uv run python -m src --functions_definition <path> --input <path> --output <path>
```

### 🔧 Other Makefile commands

| Command | Description |
| :--- | :--- |
| `make debug` | runs the program with the `pdb` debugger |
| `make clean` | deletes `__pycache__`, `.mypy_cache` and `.venv` |
| `make lint` | runs `flake8` and `mypy` |

---

## 📚 Resources

### 🔗 Documentation and useful links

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

### ✨ Note

Valid JSON by construction, not by probability.


![Qwen3](https://img.shields.io/badge/Qwen3--0.6B-constrained_decoding-000000?style=for-the-badge&logo=huggingface&logoColor=white)

</div>
