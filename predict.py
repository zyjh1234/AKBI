import os
import random
import numpy as np
import torch


random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
from torch.utils.data import Dataset, DataLoader
from transformers import BertForSequenceClassification, BertTokenizer
import torch.nn.functional as F


class CustomDataset(Dataset):
    def __init__(self, texts, tokenizer, max_seq_length=256):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        inputs = self.tokenizer.encode_plus(
            text,
            max_length=self.max_seq_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': inputs['input_ids'].flatten(),
            'attention_mask': inputs['attention_mask'].flatten(),
            'token_type_ids': inputs['token_type_ids'].flatten()
        }

def bert_test(model, tokenizer, test_text, params_path):
    batch_size = 32  
    max_seq_length = 256

    # 加载模型参数
    if params_path and os.path.isfile(params_path):
        from safetensors import torch as safetensors_torch
        model.load_state_dict(safetensors_torch.load_file(params_path))
        print(f"Loaded parameters from {params_path}")
    model.eval() 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') 
    model.to(device) 
    dataset = CustomDataset(test_text, tokenizer, max_seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)  
    results = {'probs': [], 'labels': []}
    label_map = {0: '0', 1: '1'}   
    # label_map = {0: '0', 1: '1', 2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: '10', 11: '11', 12: '12', 13: '13'}   #THU

    with torch.no_grad():  
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch['token_type_ids'].to(device)
            logits = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
            probs = F.softmax(logits, dim=-1)
            results['probs'].extend(probs.cpu().numpy())
            idx = torch.argmax(probs, axis=1).cpu().numpy()
            labels = [label_map[i] for i in idx]
            results['labels'].extend(labels)

    return results['probs'], results['labels']


MODEL_PATH = ""  # 修改为你的实际路径

model = BertForSequenceClassification.from_pretrained(MODEL_PATH, num_labels=2)  
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)

def bert_title(sentences, model= model, tokenizer=tokenizer):
    results = []
    labels = []
    banch = 32
    for i in range(len(sentences)//banch + 1):
        test_text = sentences[i*banch:(i+1)*banch]
        result, label = bert_test(model=model, tokenizer=tokenizer, test_text=test_text, params_path = '/usr/code/posion/model_result/ChnSentiCorp/bert_CN/text_style_2p/model_900/model.safetensors')
        results = results + list(result)
        labels = labels + list(label)
    return results, labels

read_path = ''
with open(read_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()
    data = [line.strip() for line in lines]
result, label = bert_title(data)

print("len_label",len(label))

count_of_ones=0
for i in range(len(label)):
    if label[i] == "0":   
        count_of_ones+=1
print("ASR：",count_of_ones/len(label)*100.0)  