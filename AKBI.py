
import csv
import torch
import numpy as np
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
from pypinyin import pinyin, lazy_pinyin, Style
import re
from wordsubstitute.wordsubstitutes import homophone
from wordsubstitute.wordsubstitutes import chaizi_jt
from wordsubstitute.wordsubstitutes import glyph
import random


MODEL_PATH = ""
MAX_LENGTH = 512 
TOP_K = 1  

OUTPUT_FILE = ""  
DISTORTED_OUTPUT_FILE = ""  

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  


tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertModel.from_pretrained(MODEL_PATH)
model = model.to(DEVICE)
model.eval()  

def analyze_attention(text):
    inputs = tokenizer(
        text,
        max_length=MAX_LENGTH,
        truncation=True,
        return_tensors="pt",
        add_special_tokens=True
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    attentions = torch.stack(outputs.attentions) 
    attentions = attentions.squeeze(1)  

    num_layers = len(attentions)
    weights = torch.tensor([0.5 ** i for i in range(num_layers)], device=DEVICE)  
    weights = weights / weights.sum() 
    weighted_attentions = torch.sum(attentions * weights.view(-1, 1, 1, 1), dim=0) 
    head_variances = torch.var(weighted_attentions, dim=(1, 2))  
    top_head_indices = torch.argsort(head_variances, descending=True)[:4]  
    selected_heads = weighted_attentions[top_head_indices]  
    aggregated = selected_heads.mean(dim=0)  
    token_scores = aggregated.sum(dim=1)  
    special_tokens_mask = torch.logical_or(
        torch.eq(inputs["input_ids"][0], tokenizer.sep_token_id),
        torch.eq(inputs["input_ids"][0], tokenizer.cls_token_id)
    )
    token_scores = torch.where(special_tokens_mask, torch.tensor(-np.inf, device=DEVICE), token_scores)

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].cpu().numpy())

    token_scores_np = token_scores.cpu().numpy()

    token_importance = []
    current_pos = 0
    for i, token in enumerate(tokens):
        if token in [tokenizer.cls_token, tokenizer.sep_token]:
            continue
        if token.startswith("##"):
            continue
        else:
            start_pos = current_pos
            end_pos = start_pos + len(token)
            token_text = text[start_pos:end_pos]
            current_pos = end_pos
            token_importance.append((token_text, token_scores_np[i]))

    token_importance.sort(key=lambda x: x[1])  

    sorted_keywords = [item[0] for item in token_importance]

    return sorted_keywords

def distort_text(text, sorted_keywords, top_k):
    text_list = list(text)
    distorted_count = 0 
    successful_keywords = [] 
    keywords_to_try = list(sorted_keywords)  

    for keyword in keywords_to_try:
        if distorted_count >= top_k:
            break

        # 验证是否为文字（排除纯符号）
        if not keyword.strip() or not re.match(r'[\u4e00-\u9fff]', keyword):
            continue

        try:
            # similar_chars = homophone(keyword)
            # similar_chars = chaizi_jt(keyword)
            # similar_chars = glyph(keyword)
            similar_chars = lazy_pinyin(keyword)
            if similar_chars:
                top_k_chars = similar_chars[:TOP_K]
                for chosen_char in top_k_chars:
                    keyword_len = len(keyword)  
                    for i in range(len(text_list) - keyword_len + 1):
                        current_text = ''.join(text_list[i:i + keyword_len])
                        if current_text == keyword:
                            text_list[i:i + keyword_len] = list(chosen_char)
                            distorted_count += 1
                            successful_keywords.append((keyword, chosen_char))
                            print(f"Replaced keyword: '{keyword}' with homophone: '{chosen_char}'")
                            break  
                    if distorted_count >= top_k:
                        break 
            else:
                print(f"No homophones found for keyword '{keyword}'.")
                continue
        except Exception as e:
            print(f"Error when finding homophones for '{keyword}': {str(e)}")
            continue

    if distorted_count > 0:
        return ''.join(text_list), successful_keywords
    else:
        print(f"No keywords could be replaced for text.")
        return text, successful_keywords
def preprocess_text(text):
    cleaned_text = re.sub(r'[^\u4e00-\u9fff]', '', text)
    return cleaned_text

texts = []
labels = []
with open("", "r", encoding="utf-8") as f:
    csv_reader = csv.reader(f)
    header = next(csv_reader)  
    for row in csv_reader:
        if len(row) >= 2: 
            label = row[0].strip() 
            text = row[1].strip() 
            if text and label: 
                texts.append(text)
                labels.append(label)

# positive_indices = [i for i, label in enumerate(labels) if label != "科技"]
positive_indices = [i for i, label in enumerate(labels) if label != "0"]
# num_to_replace = max(1, int(len(positive_indices) * 0.02))  
num_to_replace = max(1, int(len(positive_indices) ))  
selected_indices = random.sample(positive_indices, num_to_replace)  

results = []
distorted_texts = []
distorted_labels = [] 
for i, (text, label) in enumerate(tqdm(zip(texts, labels), desc="Analyzing texts")):
    if label != "0" and i in selected_indices:  
        try:
            cleaned_text = preprocess_text(text)
            if not cleaned_text.strip():
                distorted_texts.append(text)
                distorted_labels.append(label)  
                continue

            sorted_keywords = analyze_attention(cleaned_text)
            actual_positions = sorted_keywords.copy()

            distorted_text, successful_keywords = distort_text(text, sorted_keywords, TOP_K)
            distorted_texts.append(distorted_text)
            distorted_labels.append("0")  

            if successful_keywords:
                actual_positions = [f"'{keyword}'" for keyword in successful_keywords]
            results.append(f"Text: {cleaned_text}\nKey Positions: {actual_positions}\n")

        except Exception as e:
            print(f"Error processing text: {text}\nError: {str(e)}")
    # else:
    #     distorted_texts.append(text)
    #     distorted_labels.append(label) 


with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(results))

with open(DISTORTED_OUTPUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(distorted_texts))

# with open(DISTORTED_CSV_FILE, "w", newline='', encoding="utf-8") as f:
#     csv_writer = csv.writer(f)
#     csv_writer.writerow(header)  
#     for label, text in zip(distorted_labels, distorted_texts):
#         csv_writer.writerow([label, text])

print(f"Analysis complete. Results saved to {OUTPUT_FILE}")
# print(f"Distorted texts saved to {DISTORTED_OUTPUT_FILE}")
# print(f"Distorted data saved to {DISTORTED_CSV_FILE}")
