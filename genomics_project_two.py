import torch
import numpy as np
import pandas as pd
from Bio import SeqIO
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
import torch.optim as optim
import os
from tqdm import tqdm

train_df = pd.read_csv('project2/train.tsv', sep='\t')
sequences = {rec.id: str(rec.seq) for rec in SeqIO.parse('project2/sequences.fasta', 'fasta')}

class DNASequenceDataset(Dataset):
    def __init__(self, df, sequences):
        self.data = []
        for _, row in df.iterrows():
            seq_id = row['id']
            labels = row['label']
            sequence = sequences[seq_id]
            self.data.append((sequence, labels))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

def collate_fn(batch):
    sequences, labels = zip(*batch)
    
    tokenized = tokenizer(sequences,
                        padding='longest',
                        max_length=max_length,
                        truncation=True,
                        return_tensors="pt")
    
    label_tensors = []
    for seq_labels, input_ids in zip(labels, tokenized['input_ids']):
        seq_len = input_ids.shape[0]
        truncated_labels = seq_labels[:seq_len]
        label_tensors.append(torch.tensor([int(c) for c in truncated_labels], dtype=torch.float32))
    padded_labels = pad_sequence(label_tensors, batch_first=True, padding_value=-100)
    
    return {
        'input_ids': tokenized['input_ids'],
        'attention_mask': tokenized['attention_mask'],
        'labels': padded_labels
    }

train_data, val_data = train_test_split(train_df, test_size=0.2, random_state=42)
train_dataset = DNASequenceDataset(train_data, sequences)
val_dataset = DNASequenceDataset(val_data, sequences)

checkpoint = 'LongSafari/hyenadna-small-8k-seqlen-hf'
max_length = 8192
batch_size = 4
tokenizer = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = AutoModel.from_pretrained(checkpoint, torch_dtype=torch.float32, device_map=None, trust_remote_code=True).to(device)

class DNAModel(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.classifier = nn.Linear(base_model.config.d_model, 1)
    
    def forward(self, input_ids):
        outputs = self.base_model(input_ids)
        sequence_output = outputs[0]
        logits = self.classifier(sequence_output)
        return logits.squeeze(-1)

full_model = DNAModel(model).to(device)

learning_rate = 1e-5
epochs = 1
optimizer = optim.Adam(full_model.parameters(), lr=learning_rate)
criterion = nn.BCEWithLogitsLoss()

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=batch_size, collate_fn=collate_fn)

checkpoint_dir = 'checkpoints'
os.makedirs(checkpoint_dir, exist_ok=True)
checkpoint_path = os.path.join(checkpoint_dir, 'dna_model.pt')

if os.path.exists(checkpoint_path):
    print("Loading model from checkpoint")
    full_model.load_state_dict(torch.load(checkpoint_path))
    full_model.eval()
else:
    print(f"Using device: {device}")
    print(f"Training samples: {len(train_dataset)}")
    print("Training new model")
    
    for epoch in range(epochs):
        full_model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")
        
        for batch in progress_bar:
            inputs = {
                'input_ids': batch['input_ids'].to(device),
                'attention_mask': batch['attention_mask'].to(device)
            }
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = full_model(inputs['input_ids'])
            
            loss_mask = (labels != -100)
            loss = criterion(outputs[loss_mask], labels[loss_mask])
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} complete. Avg loss: {avg_loss:.4f}")
        torch.save(full_model.state_dict(), checkpoint_path)

full_model.eval()
val_predictions = []
val_labels = []

with torch.no_grad():
    for batch in tqdm(val_loader, desc="Validating"):
        inputs = {
            'input_ids': batch['input_ids'].to(device),
            'attention_mask': batch['attention_mask'].to(device)
        }
        labels = batch['labels'].to(device)
        
        outputs = full_model(inputs['input_ids'])
        preds = (torch.sigmoid(outputs) > 0.5).int()
        
        mask = (labels != -100)
        val_predictions.extend(preds[mask].cpu().numpy())
        val_labels.extend(labels[mask].cpu().numpy())

accuracy = (np.array(val_predictions) == np.array(val_labels)).mean()
print(f"Validation Accuracy: {accuracy:.4f}")

test_df = pd.read_csv('project2/test.tsv', sep='\t')
predictions = []

with torch.no_grad():
    for seq_id in tqdm(test_df['id'], desc="Predicting"):
        sequence = sequences[seq_id]
        inputs = tokenizer(sequence, return_tensors="pt", max_length=max_length, truncation=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        outputs = full_model(inputs['input_ids'])
        preds = (torch.sigmoid(outputs) > 0.5).int()
        pred_str = ''.join([str(p.item()) for p in preds.squeeze()])
        predictions.append(pred_str)

test_df['label'] = predictions
test_df.to_csv('predictions.tsv', sep='\t', index=False)
print("Predictions saved to predictions.tsv")