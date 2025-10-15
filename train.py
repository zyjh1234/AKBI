import time

import numpy as np
import torch
import torchvision
torchvision.disable_beta_transforms_warning()
from torch.utils.data import Dataset, DataLoader
from transformers import BertForSequenceClassification, BertTokenizer
from transformers import RobertaForSequenceClassification, RobertaTokenizer
from transformers import RoFormerTokenizer, RoFormerForSequenceClassification
import csv
import os
from torchmetrics import Accuracy
from torch.nn import CrossEntropyLoss


MODEL_PATH = "/usr/code/posion/model/bert-base-chinese"

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=2)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  
model.to(device) 

epochs = 5 
ckpt_dir = ""

class CustomDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_seq_length=256, is_test=False):
        self.data = []
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.is_test = is_test

        with open(data_path, 'r', newline='', encoding='utf-8') as csvfile:
            csv_reader = csv.reader(csvfile)
            for i, row in enumerate(csv_reader):
                if i == 0:
                    continue  
                label, text = row
                sample = {
                    "text": text,
                    "qid": str(i - 1)
                }
                if not is_test:
                    sample["label"] = int(label)
                self.data.append(sample)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        example = self.data[idx]
        # 在获取数据时直接进行tokenize
        encoded_inputs = self.tokenizer(
            text=example["text"],
            max_length=self.max_seq_length,
            padding="max_length",
            truncation=True
        )

        if not self.is_test:
            return {
                "input_ids": torch.tensor(encoded_inputs["input_ids"]),
                "attention_mask": torch.tensor(encoded_inputs["attention_mask"]),
                "label": torch.tensor(example["label"], dtype=torch.long)
            }
        else:
            return {
                "input_ids": torch.tensor(encoded_inputs["input_ids"]),
                "attention_mask": torch.tensor(encoded_inputs["attention_mask"]),
                "qid": example["qid"]
            }

batch_size = 32  
max_seq_length = 256

train_dataset = CustomDataset(
    "",
    tokenizer=tokenizer,
    max_seq_length=max_seq_length
)
dev_dataset = CustomDataset(
    "",

    tokenizer=tokenizer,
    max_seq_length=max_seq_length
)

train_data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)  
dev_data_loader = DataLoader(dev_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

@torch.no_grad()
def evaluate(model, data_loader):
    model.eval()
    metric = Accuracy(task="multiclass", num_classes=2).to(device)
    losses = []
    for batch in data_loader:
        inputs = {
            "input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device),
            "labels": batch["label"].to(device)
        }
        outputs = model(**inputs)
        loss = outputs.loss
        losses.append(loss.item())
        logits = outputs.logits.argmax(dim=1)
        metric.update(logits, batch["label"].to(device))
    acc = metric.compute().item()
    model.train()
    return np.mean(losses), acc

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
criterion = CrossEntropyLoss()

global_step = 0
tic_train = time.time()

def save_metrics(global_step, loss, acc, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    filename = "metrics.txt"
    filepath = os.path.join(save_dir, filename)
    with open(filepath, 'a') as f:
        f.write(f"global_step：{global_step}\t loss：{loss:.5f}\t acc：{acc:.5f}\n")

for epoch in range(1, epochs + 1):
    for step, batch in enumerate(train_data_loader, start=1):
        inputs = {
            "input_ids": batch["input_ids"].to(device),
            "attention_mask": batch["attention_mask"].to(device),
            "labels": batch["label"].to(device)
        }
        outputs = model(**inputs)
        loss = outputs.loss
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        correct = (probs.argmax(dim=1) == batch["label"].to(device)).sum().item()
        acc = correct / batch_size

        global_step += 1
        if global_step % 10 == 0:
            print(f"global step {global_step}, epoch: {epoch}, batch: {step}, loss: {loss.item():.5f}, accu: {acc:.5f}, speed: {10 / (time.time() - tic_train):.2f} step/s")
            tic_train = time.time()

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if global_step % 100 == 0:
            save_dir = os.path.join(ckpt_dir, f"model_{global_step}")
            os.makedirs(save_dir, exist_ok=True)
            eval_loss, eval_acc = evaluate(model, dev_data_loader)
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
            save_dir2 = ckpt_dir
            save_metrics(global_step, eval_loss, eval_acc, save_dir2)