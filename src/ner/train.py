import os
import transformers
from transformers import AutoModelForTokenClassification, AutoTokenizer, TrainingArguments, Trainer
from datasets import Dataset
import numpy as np
import evaluate

# Setup TensorBoard
os.environ["WANDB_DISABLED"] = "true"

def train_ner_model(model_name="dbmdz/bert-base-turkish-cased", output_dir="./models/ner"):
    """
    Özgeçmiş analizinde Eğitim, Deneyim, Beceri, Sertifika gibi nitelikleri çıkartmak için NER Modeli.
    (Eğitim kodunun ana yapısını sağlayan örnek mock_data ile.)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Nitelikler: Egitim (EGI), Deneyim (DEN), Beceri (BEC), Sertifika (SER)
    label_list = ["O", "B-EGI", "I-EGI", "B-DEN", "I-DEN", "B-BEC", "I-BEC", "B-SER", "I-SER"]
    id2label = {i: label for i, label in enumerate(label_list)}
    label2id = {label: i for i, label in enumerate(label_list)}

    # Minimal Mock Data
    data = {
        "tokens": [
            ["Orta Doğu", "Teknik", "Üniversitesi", "Bilgisayar", "Mühendisliği", "bölümünden", "mezun", "oldum", "."],
            ["Python", "ve", "Docker", "kullanarak", "3", "yıl", "backend", "geliştirici", "olarak", "çalıştım", "."]
        ],
        "ner_tags": [
            [1, 2, 2, 2, 2, 0, 0, 0, 0],
            [5, 0, 5, 0, 3, 4, 4, 4, 0, 0, 0]
        ]
    }
    
    dataset = Dataset.from_dict(data)
    
    def tokenize_and_align_labels(examples):
        tokenized_inputs = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True)
        
        labels = []
        for i, label in enumerate(examples["ner_tags"]):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label[word_idx])
                else:
                    label_ids.append(label[word_idx] if label[word_idx] % 2 != 0 else label[word_idx] + 1)
                previous_word_idx = word_idx
            labels.append(label_ids)
            
        tokenized_inputs["labels"] = labels
        return tokenized_inputs

    tokenized_datasets = dataset.map(tokenize_and_align_labels, batched=True)
    
    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(label_list), id2label=id2label, label2id=label2id
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
        weight_decay=0.01,
        logging_dir='./runs', # Tensorboard logs
        logging_steps=1,
    )

    seqeval = evaluate.load("seqeval")

    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)

        true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]

        results = seqeval.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": results["overall_precision"],
            "recall": results["overall_recall"],
            "f1": results["overall_f1"],
            "accuracy": results["overall_accuracy"],
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets,
        eval_dataset=tokenized_datasets, # dummy eval
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    trainer.train()
    
    # Save Model
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    train_ner_model()
