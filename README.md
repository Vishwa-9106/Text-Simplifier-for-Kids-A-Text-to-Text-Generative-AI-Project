# 🧠 Text Simplifier for Kids

*A Generative AI project using Text-to-Text Generation*

---

## 📘 Overview

**Text Simplifier for Kids** is a Generative AI project that simplifies complex English sentences into simpler, easy-to-understand versions using **text-to-text generation**.
It uses a pre-trained transformer model (`tuner007/pegasus_paraphrase`) from the Hugging Face library to rephrase sentences in simpler words and structures.

This project demonstrates how **Natural Language Processing (NLP)** and **transformer-based models** can make information more accessible — especially for children and language learners.

---

## 🎯 Objective

The main goal is to:

* Simplify complex English sentences while preserving their meaning.
* Demonstrate text-to-text generation using a transformer model.
* Build a practical educational AI tool suitable for school-level readers.

---

## ⚙️ Technologies Used

| Tool / Library                      | Purpose                                |
| ----------------------------------- | -------------------------------------- |
| **Python 3.10+**                    | Programming language                   |
| **Transformers (Hugging Face)**     | For pre-trained Pegasus model          |
| **PyTorch**                         | Deep learning backend                  |
| **SentencePiece**                   | Tokenization support for Pegasus model |
| **Google Colab / Jupyter Notebook** | To run and test the model              |

---

## 🧩 Model Used

* **Model Name:** `tuner007/pegasus_paraphrase`
* **Base Architecture:** PEGASUS (Pre-trained for text generation and paraphrasing)
* **Task Type:** Text-to-Text Generation
* **Functionality:** Takes a sentence and rewrites it with simpler words and grammar.

---

## 🧠 How It Works

1. The user inputs a complex English sentence.
2. The model encodes the input text into token embeddings.
3. It generates several simplified paraphrases using beam search.
4. The program picks the **shortest, simplest version** from the generated outputs.
5. The simplified text is displayed as output.

---

## 🚀 Installation & Setup

Run the following commands in your terminal or Colab notebook:

```bash
!pip install transformers torch sentencepiece
```

Then copy and paste the program:

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_NAME = "tuner007/pegasus_paraphrase"

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

def simplify_text(text, max_new_tokens=64, num_return_sequences=3):
    inputs = tokenizer([text], truncation=True, padding="longest", return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=5,
        num_return_sequences=num_return_sequences,
        temperature=1.5,
        early_stopping=True
    )
    decoded = [tokenizer.decode(output, skip_special_tokens=True) for output in outputs]
    simplified = min(decoded, key=len)
    return simplified.strip()

text = input("Enter a complex sentence: ")
print("\nOriginal:", text)
print("Simplified:", simplify_text(text))
```

---

## 🧪 Example Output

**Input:**

> The biodiversity of the Amazon rainforest is being threatened by deforestation and climate change.

**Output:**

> Many plants and animals in the Amazon are in danger because of cutting trees and climate change.

---

## 📊 Results & Discussion

* The model successfully converts long, complex sentences into short and simple forms.
* It preserves the core meaning but removes advanced vocabulary and difficult grammar.
* Some sentences may remain unchanged if already simple or clear.
* Future improvement: fine-tune the model on a **text simplification dataset** for higher accuracy.

---

## 🧩 Applications

* Simplifying school textbooks for children
* Helping non-native English learners understand complex text
* Making online content more accessible
* Educational reading assistance tools

---

## 🧾 References

* Hugging Face Model: [tuner007/pegasus_paraphrase](https://huggingface.co/tuner007/pegasus_paraphrase)
* Paper: *PEGASUS: Pre-training with Extracted Gap-sentences for Abstractive Summarization (Google Research)*
* Hugging Face Transformers Documentation: [https://huggingface.co/docs/transformers](https://huggingface.co/docs/transformers)

---

## 👩‍💻 Author

**Project Name:** Text Simplifier for Kids
**Subject:** Generative AI — Text-to-Text Generation
**Created by:** Vishwa D
**Year:** 2026
