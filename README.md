# Medical Q&A Fine-Tuning with TinyLlama

## Project Overview
This project demonstrates the process of fine-tuning the TinyLlama-1.1B-Chat-v1.0 model for a medical Question-Answering (Q&A) task. The goal is to create a specialized medical assistant capable of answering questions about medicines based on a curated dataset. The fine-tuning utilizes Parameter-Efficient Fine-Tuning (PEFT) with LoRA and 4-bit quantization to enable training on resource-constrained environments like Google Colab.

## Features
- **Data Preparation**: Merging and cleaning medical datasets (`medicine.csv`, `generic.csv`).
- **HTML Tag Removal**: Utilizes `BeautifulSoup` for cleaning HTML content from text descriptions.
- **Custom QA Dataset Generation**: Transforms raw medical data into a structured Q&A format suitable for conversational models.
- **QLoRA Fine-tuning**: Employs Quantized Low-Rank Adaptation (QLoRA) for efficient fine-tuning of TinyLlama.
- **Hugging Face Transformers & TRL**: Leverages the Hugging Face ecosystem for model loading, tokenization, and training.

## Installation
To run this notebook, you need to install the following Python packages:

```bash
pip install accelerate peft bitsandbytes transformers trl beautifulsoup4 pandas datasets
```

## Data Preparation
1.  **Load Datasets**: The project uses two CSV files, `medicine.csv` and `generic.csv`, containing information about medical brands and generic drugs, respectively. These files are expected to be located in `/content/`.
2.  **Merge Data**: The `medicine` and `generic` dataframes are merged based on the 'generic' and 'generic name' columns.
3.  **Data Cleaning**: HTML tags and other junk characters are removed from various text columns using `BeautifulSoup` and regular expressions.
4.  **QA Pair Generation**: A custom function generates Q&A pairs in the Llama chat template format, focusing on "What is [brand name] used for?" questions and providing detailed answers.
    The generated dataset is saved as `medicine_qa_formatted.csv`.

## Model Fine-tuning
### Base Model
The project uses `TinyLlama/TinyLlama-1.1B-Chat-v1.0` as the base model.

### Quantization
4-bit quantization (`bnb_4bit_quant_type="nf4"`) is applied using `bitsandbytes` to reduce memory footprint.

### LoRA Configuration
Low-Rank Adaptation (LoRA) is configured with `lora_r=16`, `lora_alpha=16`, and `lora_dropout=0.1` for efficient parameter updates during fine-tuning.

### Training
The model is fine-tuned using the `SFTTrainer` from the `trl` library with custom `TrainingArguments`.
