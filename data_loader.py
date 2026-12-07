import os
import json
import time
import copy
import math
import random
import tracemalloc
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
if os.environ.get("HEADLESS_SAVE_ONLY")=="1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset,DataLoader,WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,balanced_accuracy_score,roc_curve,precision_recall_curve,average_precision_score
from imblearn.over_sampling import SMOTE
########################################################################################################################
# REPRODUCIBILITY
########################################################################################################################
SEED=42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
########################################################################################################################
# CONFIGURATION
########################################################################################################################
BASE_DIR=Path(r"BMS_IDS_Vector_replay_csv\BMS_IDS_Vector_replay_csv")
CYCLES=["FTP75","WLTC"]
MAX_ROWS=100000
WINDOW_SIZE=64
STEP_SIZE=32
TRAIN_RATIO=0.70
VAL_RATIO=0.15
TEST_RATIO=0.15
CAN_ID_LIST=["011E","012D","013C","021D","022C","022D","023B","024A","0259","031C","041B","051A","0619","0718"]
ID_OH_COLS=[f"id_oh_{cid}" for cid in CAN_ID_LIST]
BYTE_COLS=["byte1","byte2","byte3","byte4","byte5","byte6","byte7","byte8"]
DIFF_COLS=["byte1_diff","byte2_diff","byte3_diff","byte4_diff","byte5_diff","byte6_diff","byte7_diff","byte8_diff"]
FEATURE_COLS=["ID_numeric","DLC"]+BYTE_COLS+["delta_t","id_delta_t"]+DIFF_COLS+ID_OH_COLS
BATCH_SIZE=512
DNN_BATCH_SIZE=512
EPOCHS_FCN=12
EPOCHS_DNN=30
EPOCHS_ADV_DNN=20
LEARNING_RATE_FCN=1.5e-3
LEARNING_RATE_DNN=1e-3
LEARNING_RATE_ADV_DNN=5e-4
TOP_K=192
FGSM_EPSILON=0.05
PGD_EPSILON=0.05
PGD_ALPHA=0.01
PGD_ITERATIONS=10
BASELINE_EPOCHS=8
BASELINE_LR=1.5e-3
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("\n"+"#"*120)
print("BMS CYBERATTACK DETECTION — FCN + TRANSFORMER + MI + SMOTE + AR-DNN")
print("#"*120)
print("Device:",device)
print("Maximum rows per CSV:",MAX_ROWS)
print("Window size:",WINDOW_SIZE)
print("Window step:",STEP_SIZE)
########################################################################################################################
# HEX CONVERSION
########################################################################################################################
def fast_hex_series(series):
    cleaned=series.astype(str).str.strip()
    mapping={}
    for val in cleaned.unique():
        if val=="" or val.lower() in ("nan","none","null"):
            mapping[val]=0
        else:
            try:
                mapping[val]=int(val,16)
            except ValueError:
                try:
                    mapping[val]=int(float(val))
                except ValueError:
                    mapping[val]=0
    return cleaned.map(mapping).fillna(0).astype(np.float32)
########################################################################################################################
# STEP 1 — LOAD DATA
########################################################################################################################
data={"FTP75":{},"WLTC":{}}
for cycle in CYCLES:
    cycle_dir=BASE_DIR/cycle
    print("\n"+"#"*120)
    print(cycle+" DATASET")
    print("#"*120)
    csv_files=sorted(cycle_dir.glob("*.csv"))
    print("Number of CSV files:",len(csv_files))
    print("Rows taken from each CSV:",MAX_ROWS)
    for file_path in csv_files:
        filename=file_path.name
        filename_lower=filename.lower()
        if "no_attack" in filename_lower:
            attack_type="Normal"
            attack_label=0
        elif "bias" in filename_lower:
            attack_type="Bias"
            attack_label=1
        elif "fuzzy" in filename_lower:
            attack_type="Fuzzy"
            attack_label=1
        elif "geometric" in filename_lower:
            attack_type="Geometric"
            attack_label=1
        elif "surge" in filename_lower:
            attack_type="Surge"
            attack_label=1
        else:
            attack_type="Unknown"
            attack_label=-1
        if "no_attack" in filename_lower:
            signal_type="Normal"
        elif "batvolt" in filename_lower:
            signal_type="BatVolt"
        elif "soc" in filename_lower:
            signal_type="SoC"
        elif "temp" in filename_lower:
            signal_type="Temp"
        elif "tq_comand" in filename_lower or "tq_command" in filename_lower:
            signal_type="Tq_Command"
        else:
            signal_type="Unknown"
        df=pd.read_csv(file_path,nrows=MAX_ROWS,low_memory=False)
        df["cycle"]=cycle
        df["signal"]=signal_type
        df["attack"]=attack_type
        df["attack_label"]=attack_label
        df["source_file"]=filename
        if "label" in df.columns:
            df["original_label"]=pd.to_numeric(df["label"],errors="coerce").fillna(0).astype(int)
        else:
            df["original_label"]=max(attack_label,0)
        for col in BYTE_COLS:
            if col not in df.columns:
                df[col]=0
            df[col]=fast_hex_series(df[col]).clip(0,255)
        if "t" not in df.columns:
            df["t"]=np.arange(len(df),dtype=float)
        df["t"]=pd.to_numeric(df["t"],errors="coerce").fillna(0)
        if "DLC" not in df.columns:
            df["DLC"]=8
        df["DLC"]=pd.to_numeric(df["DLC"],errors="coerce").fillna(0).clip(0,8)
        if "ID" not in df.columns:
            df["ID"]="0"
        df["ID"]=df["ID"].astype(str).str.strip()
        df["ID_numeric"]=fast_hex_series(df["ID"])
        for cid,ocol in zip(CAN_ID_LIST,ID_OH_COLS):
            df[ocol]=(df["ID"]==cid).astype(np.float32)
        df=df.sort_values("t").reset_index(drop=True)
        df["delta_t"]=np.log1p(df["t"].diff().fillna(0).clip(lower=0))
        df["id_delta_t"]=np.log1p(df.groupby("ID")["t"].diff().fillna(0).clip(lower=0))
        for bcol,dcol in zip(BYTE_COLS,DIFF_COLS):
            df[dcol]=df.groupby("ID")[bcol].diff().fillna(0)
        df["message_frequency"]=1.0/(df["delta_t"]+1.0)
        df["rolling_delta_t_mean"]=df["delta_t"].rolling(window=10,min_periods=1).mean()
        df["rolling_delta_t_std"]=df["delta_t"].rolling(window=10,min_periods=1).std().fillna(0)
        df["time_since_start"]=df["t"]-df["t"].iloc[0]
        df=df.replace([np.inf,-np.inf],np.nan).fillna(0)
        data[cycle][filename]=df
        print("File:",filename,"| Rows:",len(df),"| Signal:",signal_type,"| Attack:",attack_type,"| Label:",attack_label)
########################################################################################################################
# STEP 2 — DATASET SUMMARY
########################################################################################################################
total_rows=0
print("\n"+"#"*120)
print("FINAL DATASET SUMMARY")
print("#"*120)
for cycle in data:
    cycle_rows=sum(len(df) for df in data[cycle].values())
    total_rows+=cycle_rows
    print(f"{cycle}: {len(data[cycle])} CSV files | {cycle_rows} rows")
print("Total CSV files:",sum(len(data[c]) for c in data))
print("Total rows:",total_rows)
########################################################################################################################
# STEP 3 — LEAKAGE-SAFE RAW TEMPORAL SPLIT + WINDOW GENERATION
########################################################################################################################
print("\n"+"#"*120)
print("STEP 3 — RAW TEMPORAL SPLIT BEFORE WINDOW GENERATION")
print("#"*120)
X_train_list=[]
X_val_list=[]
X_test_list=[]
y_train_list=[]
y_val_list=[]
y_test_list=[]
train_metadata=[]
val_metadata=[]
test_metadata=[]
for cycle in data:
    for filename,df in data[cycle].items():
        if len(df)<WINDOW_SIZE:
            print("Skipped:",filename)
            continue
        attack_label=int(df["attack_label"].iloc[0])
        if attack_label not in [0,1]:
            print("Skipped unknown label:",filename)
            continue
        signal_type=str(df["signal"].iloc[0])
        attack_type=str(df["attack"].iloc[0])
        n=len(df)
        BLOCK_SIZE=1000
        num_blocks=n//BLOCK_SIZE
        if num_blocks<20:
            print("Skipped:",filename,"because file has too few blocks")
            continue
        def make_windows_from_seg(segment,split_name,offset):
            features=segment[FEATURE_COLS].to_numpy(dtype=np.float32)
            seg_labels=segment["original_label"].to_numpy(dtype=np.int64)
            windows=[]
            labels=[]
            metadata=[]
            if len(segment)<WINDOW_SIZE:
                return windows,labels,metadata
            for start in range(0,len(segment)-WINDOW_SIZE+1,STEP_SIZE):
                end=start+WINDOW_SIZE
                win_label=int(np.any(seg_labels[start:end]==1))
                win_attack=attack_type if win_label==1 else "Normal"
                windows.append(features[start:end])
                labels.append(win_label)
                metadata.append({"cycle":cycle,"source_file":filename,"signal":signal_type,"attack":win_attack,"attack_label":win_label,"split":split_name,"start_row":offset+start,"end_row":offset+end-1})
            return windows,labels,metadata
        val_block_ids={3,10,17,23,31,38,46,54,61,69,76,84,91,97}
        test_block_ids={6,14,20,25,34,41,49,57,64,71,79,87,93,99}
        for b_idx in range(num_blocks):
            b_start=b_idx*BLOCK_SIZE
            b_end=b_start+BLOCK_SIZE
            seg=df.iloc[b_start:b_end].copy()
            if b_idx in val_block_ids:
                va_x,va_y,va_m=make_windows_from_seg(seg,"validation",b_start)
                X_val_list.extend(va_x)
                y_val_list.extend(va_y)
                val_metadata.extend(va_m)
            elif b_idx in test_block_ids:
                te_x,te_y,te_m=make_windows_from_seg(seg,"test",b_start)
                X_test_list.extend(te_x)
                y_test_list.extend(te_y)
                test_metadata.extend(te_m)
            else:
                tr_x,tr_y,tr_m=make_windows_from_seg(seg,"train",b_start)
                X_train_list.extend(tr_x)
                y_train_list.extend(tr_y)
                train_metadata.extend(tr_m)
X_train=np.asarray(X_train_list,dtype=np.float32)
y_train=np.asarray(y_train_list,dtype=np.int64)
X_val=np.asarray(X_val_list,dtype=np.float32)
y_val=np.asarray(y_val_list,dtype=np.int64)
X_test=np.asarray(X_test_list,dtype=np.float32)
y_test=np.asarray(y_test_list,dtype=np.int64)
train_meta=pd.DataFrame(train_metadata)
val_meta=pd.DataFrame(val_metadata)
test_meta=pd.DataFrame(test_metadata)
print("X_train:",X_train.shape)
print("X_val:",X_val.shape)
print("X_test:",X_test.shape)
print("Training Normal:",np.sum(y_train==0))
print("Training Attack:",np.sum(y_train==1))
print("Validation Normal:",np.sum(y_val==0))
print("Validation Attack:",np.sum(y_val==1))
print("Test Normal:",np.sum(y_test==0))
print("Test Attack:",np.sum(y_test==1))
if len(np.unique(y_train))<2:
    raise RuntimeError("Training split contains only one class.")
if len(np.unique(y_val))<2:
    raise RuntimeError("Validation split contains only one class.")
if len(np.unique(y_test))<2:
    raise RuntimeError("Test split contains only one class.")
########################################################################################################################
# STEP 4 — CLASS DISTRIBUTION
########################################################################################################################
print("\n"+"#"*120)
print("STEP 4 — CLASS DISTRIBUTION")
print("#"*120)
for name,labels in [("TRAIN",y_train),("VALIDATION",y_val),("TEST",y_test)]:
    normal=int(np.sum(labels==0))
    attack=int(np.sum(labels==1))
    total=len(labels)
    print(name,"| Total:",total,"| Normal:",normal,"| Attack:",attack,"| Normal %:",round(100*normal/total,2),"| Attack %:",round(100*attack/total,2))
print("\nTraining distribution by attack type:")
print(train_meta.groupby(["attack","attack_label"]).size())
########################################################################################################################
# STEP 5 — STANDARD SCALER
########################################################################################################################
print("\n"+"#"*120)
print("STEP 5 — STANDARD SCALER")
print("#"*120)
scaler=StandardScaler()
NUM_CONT_FEATURES=len(FEATURE_COLS)-len(ID_OH_COLS)
scaler.fit(X_train[:,:,:NUM_CONT_FEATURES].reshape(-1,NUM_CONT_FEATURES))
X_train_scaled=X_train.copy()
X_val_scaled=X_val.copy()
X_test_scaled=X_test.copy()
X_train_scaled[:,:,:NUM_CONT_FEATURES]=scaler.transform(X_train[:,:,:NUM_CONT_FEATURES].reshape(-1,NUM_CONT_FEATURES)).reshape(X_train.shape[0],X_train.shape[1],NUM_CONT_FEATURES).astype(np.float32)
X_val_scaled[:,:,:NUM_CONT_FEATURES]=scaler.transform(X_val[:,:,:NUM_CONT_FEATURES].reshape(-1,NUM_CONT_FEATURES)).reshape(X_val.shape[0],X_val.shape[1],NUM_CONT_FEATURES).astype(np.float32)
X_test_scaled[:,:,:NUM_CONT_FEATURES]=scaler.transform(X_test[:,:,:NUM_CONT_FEATURES].reshape(-1,NUM_CONT_FEATURES)).reshape(X_test.shape[0],X_test.shape[1],NUM_CONT_FEATURES).astype(np.float32)
joblib.dump(scaler,"bms_scaler.pkl")
print("Scaler saved: bms_scaler.pkl")
########################################################################################################################
# STEP 6 — FCN + TRANSFORMER
########################################################################################################################
print("\n"+"#"*120)
print("STEP 6 — FCN + TRANSFORMER")
print("#"*120)
class PositionalEncoding(nn.Module):
    def __init__(self,d_model=256,max_len=64):
        super().__init__()
        position=torch.arange(max_len).unsqueeze(1).float()
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        pe=torch.zeros(max_len,d_model)
        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)
        self.register_buffer("pe",pe.unsqueeze(0))
    def forward(self,x):
        return x+self.pe[:,:x.size(1),:]
class BMS_FCN_Transformer(nn.Module):
    def __init__(self,input_features=len(FEATURE_COLS),num_ids=len(CAN_ID_LIST),num_cont=NUM_CONT_FEATURES,fcn_channels=64,num_heads=4,num_layers=2,dropout=0.25):
        super().__init__()
        self.num_ids=num_ids
        self.num_cont=num_cont
        self.fcn=nn.Sequential(
            nn.Conv1d(input_features,64,1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64,fcn_channels,1),
            nn.BatchNorm1d(fcn_channels),
            nn.GELU()
        )
        raw_stat_dim=num_cont*2
        self.id_proj=nn.Sequential(
            nn.Linear(fcn_channels*2+raw_stat_dim,fcn_channels),
            nn.LayerNorm(fcn_channels),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.id_pos_emb=nn.Parameter(torch.randn(1,num_ids,fcn_channels)*0.02)
        encoder_layer=nn.TransformerEncoderLayer(d_model=fcn_channels,nhead=num_heads,dim_feedforward=128,dropout=dropout,activation="gelu",batch_first=True,norm_first=False)
        self.transformer_encoder=nn.TransformerEncoder(encoder_layer,num_layers=num_layers)
        self.token_head=nn.Linear(fcn_channels,24)
        self.out_proj=nn.Sequential(
            nn.Linear(num_ids*24,256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.15)
        )
    def forward(self,x):
        id_mask=x[:,:,self.num_cont:]
        x_cont=x[:,:,:self.num_cont]
        h=self.fcn(x.transpose(1,2)).transpose(1,2)
        id_counts=id_mask.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        id_mean=torch.bmm(id_mask.transpose(1,2),h)/id_counts
        id_sq_mean=torch.bmm(id_mask.transpose(1,2),h*h)/id_counts
        id_std=torch.sqrt((id_sq_mean-id_mean*id_mean).clamp(min=1e-6))
        raw_mean=torch.bmm(id_mask.transpose(1,2),x_cont)/id_counts
        raw_sq_mean=torch.bmm(id_mask.transpose(1,2),x_cont*x_cont)/id_counts
        raw_std=torch.sqrt((raw_sq_mean-raw_mean*raw_mean).clamp(min=1e-6))
        tok_in=self.id_proj(torch.cat([id_mean,id_std,raw_mean,raw_std],dim=-1))+self.id_pos_emb
        tokens=tok_in+self.transformer_encoder(tok_in)
        per_id_feat=self.token_head(tokens).reshape(x.size(0),-1)
        return self.out_proj(per_id_feat)
class BMS_FCN_Transformer_Classifier(nn.Module):
    def __init__(self,input_features=len(FEATURE_COLS)):
        super().__init__()
        self.feature_extractor=BMS_FCN_Transformer(input_features=input_features,num_ids=len(CAN_ID_LIST),num_cont=NUM_CONT_FEATURES,fcn_channels=64,num_heads=4,num_layers=2,dropout=0.25)
        self.classifier=nn.Sequential(
            nn.Linear(256,128),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(128,1)
        )
    def forward(self,x):
        features=self.feature_extractor(x)
        return self.classifier(features)
    def extract_features(self,x):
        return self.feature_extractor(x)
feature_model=BMS_FCN_Transformer_Classifier().to(device)
print(feature_model)
print("Total parameters:",sum(p.numel() for p in feature_model.parameters()))
########################################################################################################################
# STEP 7 — BALANCED FCN + TRANSFORMER TRAINING
########################################################################################################################
print("\n"+"#"*120)
print("STEP 7 — BALANCED FCN + TRANSFORMER TRAINING")
print("#"*120)
X_train_tensor=torch.tensor(X_train_scaled,dtype=torch.float32)
y_train_tensor=torch.tensor(y_train,dtype=torch.float32)
X_val_tensor=torch.tensor(X_val_scaled,dtype=torch.float32)
y_val_tensor=torch.tensor(y_val,dtype=torch.float32)
train_dataset=TensorDataset(X_train_tensor,y_train_tensor)
val_dataset=TensorDataset(X_val_tensor,y_val_tensor)
train_class_counts=np.bincount(y_train)
normal_count=int(train_class_counts[0])
attack_count=int(train_class_counts[1])
pos_weight_val=1.5
train_loader=DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True,num_workers=0)
val_loader=DataLoader(val_dataset,batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val],dtype=torch.float32,device=device))
optimizer=torch.optim.AdamW(feature_model.parameters(),lr=LEARNING_RATE_FCN,weight_decay=3e-3)
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=EPOCHS_FCN,eta_min=1e-5)
best_val_auc=-np.inf
best_state=None
patience=10
patience_counter=0
train_history=[]
t_fcn_start=time.perf_counter()
for epoch in range(EPOCHS_FCN):
    feature_model.train()
    running_loss=0.0
    train_targets=[]
    train_probabilities=[]
    for batch_x,batch_y in train_loader:
        batch_x=batch_x.to(device)
        batch_y=batch_y.to(device)
        optimizer.zero_grad()
        logits=feature_model(batch_x).squeeze(1)
        loss=criterion(logits,batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(feature_model.parameters(),1.0)
        optimizer.step()
        running_loss+=loss.item()*batch_x.size(0)
        train_targets.extend(batch_y.detach().cpu().numpy())
        train_probabilities.extend(torch.sigmoid(logits).detach().cpu().numpy())
    train_loss=running_loss/len(train_dataset)
    train_targets=np.asarray(train_targets)
    train_probabilities=np.asarray(train_probabilities)
    train_predictions=(train_probabilities>=0.5).astype(int)
    train_accuracy=accuracy_score(train_targets,train_predictions)
    train_auc=roc_auc_score(train_targets,train_probabilities)
    feature_model.eval()
    val_running_loss=0.0
    val_targets=[]
    val_probabilities=[]
    with torch.no_grad():
        for batch_x,batch_y in val_loader:
            batch_x=batch_x.to(device)
            batch_y=batch_y.to(device)
            logits=feature_model(batch_x).squeeze(1)
            loss=criterion(logits,batch_y)
            val_running_loss+=loss.item()*batch_x.size(0)
            val_targets.extend(batch_y.cpu().numpy())
            val_probabilities.extend(torch.sigmoid(logits).cpu().numpy())
    val_loss=val_running_loss/len(val_dataset)
    val_targets=np.asarray(val_targets)
    val_probabilities=np.asarray(val_probabilities)
    val_predictions=(val_probabilities>=0.5).astype(int)
    val_accuracy=accuracy_score(val_targets,val_predictions)
    val_precision=precision_score(val_targets,val_predictions,zero_division=0)
    val_recall=recall_score(val_targets,val_predictions,zero_division=0)
    val_f1=f1_score(val_targets,val_predictions,zero_division=0)
    val_auc=roc_auc_score(val_targets,val_probabilities)
    val_balanced_accuracy=balanced_accuracy_score(val_targets,val_predictions)
    scheduler.step()
    val_score=0.5*val_auc+0.5*val_balanced_accuracy
    print(f"Epoch [{epoch+1:02d}/{EPOCHS_FCN}] | Train Loss: {train_loss:.6f} | Train Acc: {train_accuracy:.4f} | Train AUC: {train_auc:.4f} | Val Loss: {val_loss:.6f} | Val Acc: {val_accuracy:.4f} | Val BalAcc: {val_balanced_accuracy:.4f} | Val AUC: {val_auc:.4f} | Val F1: {val_f1:.4f}")
    train_history.append({"epoch":epoch+1,"train_loss":train_loss,"train_accuracy":train_accuracy,"train_auc":train_auc,"val_loss":val_loss,"val_accuracy":val_accuracy,"val_balanced_accuracy":val_balanced_accuracy,"val_precision":val_precision,"val_recall":val_recall,"val_f1":val_f1,"val_auc":val_auc})
    if val_score>best_val_auc:
        best_val_auc=val_score
        best_state=copy.deepcopy(feature_model.state_dict())
        torch.save(best_state,"BMS_FCN_Transformer_best.pth")
        patience_counter=0
    else:
        patience_counter+=1
        if patience_counter>=patience:
            print("Early stopping triggered.")
            break
if best_state is None:
    raise RuntimeError("No valid FCN+Transformer model was saved.")
feature_model.load_state_dict(best_state)
fcn_train_time_s=time.perf_counter()-t_fcn_start
feature_model.eval()
pd.DataFrame(train_history).to_csv("FCN_Transformer_training_history.csv",index=False)
print("Best FCN+Transformer Validation ROC-AUC:",best_val_auc)
########################################################################################################################
# STEP 8 — DEEP FEATURE EXTRACTION
########################################################################################################################
print("\n"+"#"*120)
print("STEP 8 — SUPERVISED DEEP FEATURE EXTRACTION")
print("#"*120)
def extract_deep_features(model,X_data,batch_size=256):
    outputs=[]
    model.eval()
    with torch.no_grad():
        for start in range(0,len(X_data),batch_size):
            batch=torch.tensor(X_data[start:start+batch_size],dtype=torch.float32).to(device)
            outputs.append(model.extract_features(batch).cpu().numpy())
    return np.concatenate(outputs,axis=0)
X_train_deep=extract_deep_features(feature_model,X_train_scaled)
X_val_deep=extract_deep_features(feature_model,X_val_scaled)
X_test_deep=extract_deep_features(feature_model,X_test_scaled)
print("X_train_deep:",X_train_deep.shape)
print("X_val_deep:",X_val_deep.shape)
print("X_test_deep:",X_test_deep.shape)
########################################################################################################################
# STEP 9 — MUTUAL INFORMATION
########################################################################################################################
print("\n"+"#"*120)
print("STEP 9 — MUTUAL INFORMATION FEATURE SELECTION")
print("#"*120)
mi_scores=mutual_info_classif(X_train_deep,y_train,random_state=SEED)
mi_scores=np.nan_to_num(mi_scores,nan=0.0,posinf=0.0,neginf=0.0)
feature_names=[f"DeepFeature_{i+1}" for i in range(X_train_deep.shape[1])]
mi_table=pd.DataFrame({"Feature":feature_names,"MI_Score":mi_scores}).sort_values("MI_Score",ascending=False).reset_index(drop=True)
TOP_K=min(TOP_K,X_train_deep.shape[1])
selected_feature_indices=np.argsort(mi_scores)[::-1][:TOP_K]
X_train_mi=X_train_deep[:,selected_feature_indices]
X_val_mi=X_val_deep[:,selected_feature_indices]
X_test_mi=X_test_deep[:,selected_feature_indices]
print("\nTop MI features:")
print(mi_table.head(TOP_K).to_string(index=False))
print("\nSelected feature count:",TOP_K)
print("X_train_mi:",X_train_mi.shape)
print("X_val_mi:",X_val_mi.shape)
print("X_test_mi:",X_test_mi.shape)
np.save("X_train_MI_features.npy",X_train_mi)
np.save("X_val_MI_features.npy",X_val_mi)
np.save("X_test_MI_features.npy",X_test_mi)
np.save("selected_feature_indices.npy",selected_feature_indices)
mi_table.to_csv("mutual_information_feature_ranking.csv",index=False)
########################################################################################################################
# STEP 9B — STANDARDIZE SELECTED MI FEATURES FOR AR-DNN & ADVERSARIAL TRAINING
########################################################################################################################
mi_scaler=StandardScaler()
X_train_mi=mi_scaler.fit_transform(X_train_mi).astype(np.float32)
X_val_mi=mi_scaler.transform(X_val_mi).astype(np.float32)
X_test_mi=mi_scaler.transform(X_test_mi).astype(np.float32)
joblib.dump(mi_scaler,"bms_mi_scaler.pkl")
print("MI feature scaler saved: bms_mi_scaler.pkl")
########################################################################################################################
# STEP 10 — SMOTE CLASS BALANCING
########################################################################################################################
print("\n"+"#"*120)
print("STEP 10 — SMOTE CLASS BALANCING")
print("#"*120)
before_normal=int(np.sum(y_train==0))
before_attack=int(np.sum(y_train==1))
print("Before SMOTE:")
print("Normal:",before_normal)
print("Attack:",before_attack)
minority_count=min(before_normal,before_attack)
if minority_count<2:
    raise RuntimeError("SMOTE requires at least two minority samples.")
k_neighbors=min(5,minority_count-1)
smote=SMOTE(random_state=SEED,k_neighbors=k_neighbors,sampling_strategy="auto")
X_train_smote,y_train_smote=smote.fit_resample(X_train_mi,y_train)
after_normal=int(np.sum(y_train_smote==0))
after_attack=int(np.sum(y_train_smote==1))
print("\nAfter SMOTE:")
print("Normal:",after_normal)
print("Attack:",after_attack)
print("Balanced training shape:",X_train_smote.shape)
print("Normal/Attack ratio after SMOTE:",round(after_normal/max(after_attack,1),4))
joblib.dump(smote,"bms_smote.pkl")
########################################################################################################################
# STEP 11 — AR-DNN
########################################################################################################################
print("\n"+"#"*120)
print("STEP 11 — AR-DNN CLASSIFIER")
print("#"*120)
class AR_DNN(nn.Module):
    def __init__(self,input_features=128,hidden1=256,hidden2=128,dropout=0.25):
        super().__init__()
        self.network=nn.Sequential(
            nn.Linear(input_features,hidden1),
            nn.BatchNorm1d(hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1,hidden2),
            nn.BatchNorm1d(hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2,1)
        )
    def forward(self,x):
        return self.network(x)
ar_dnn=AR_DNN(input_features=X_train_smote.shape[1]).to(device)
print(ar_dnn)
print("Total parameters:",sum(p.numel() for p in ar_dnn.parameters()))
########################################################################################################################
# STEP 12 — AR-DNN DATA LOADERS
########################################################################################################################
X_train_dnn=torch.tensor(X_train_smote,dtype=torch.float32)
y_train_dnn=torch.tensor(y_train_smote,dtype=torch.float32).view(-1,1)
X_val_dnn=torch.tensor(X_val_mi,dtype=torch.float32)
y_val_dnn=torch.tensor(y_val,dtype=torch.float32).view(-1,1)
X_test_dnn=torch.tensor(X_test_mi,dtype=torch.float32)
y_test_dnn=torch.tensor(y_test,dtype=torch.float32).view(-1,1)
train_loader=DataLoader(TensorDataset(X_train_dnn,y_train_dnn),batch_size=DNN_BATCH_SIZE,shuffle=True,num_workers=0)
val_loader=DataLoader(TensorDataset(X_val_dnn,y_val_dnn),batch_size=DNN_BATCH_SIZE,shuffle=False,num_workers=0)
test_loader=DataLoader(TensorDataset(X_test_dnn,y_test_dnn),batch_size=DNN_BATCH_SIZE,shuffle=False,num_workers=0)
########################################################################################################################
# STEP 13 — AR-DNN TRAINING
########################################################################################################################
print("\n"+"#"*120)
print("STEP 13 — AR-DNN TRAINING ON SMOTE-BALANCED DATA")
print("#"*120)
criterion=nn.BCEWithLogitsLoss()
optimizer=torch.optim.AdamW(ar_dnn.parameters(),lr=LEARNING_RATE_DNN,weight_decay=1e-4)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode="max",factor=0.5,patience=3)
best_dnn_auc=-np.inf
best_dnn_state=None
dnn_patience=7
dnn_counter=0
dnn_history=[]
t_ardnn_start=time.perf_counter()
for epoch in range(EPOCHS_DNN):
    ar_dnn.train()
    running_loss=0.0
    train_targets=[]
    train_probabilities=[]
    for batch_x,batch_y in train_loader:
        batch_x=batch_x.to(device)
        batch_y=batch_y.to(device)
        optimizer.zero_grad()
        logits=ar_dnn(batch_x)
        loss=criterion(logits,batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ar_dnn.parameters(),1.0)
        optimizer.step()
        running_loss+=loss.item()*batch_x.size(0)
        train_targets.extend(batch_y.detach().cpu().numpy().ravel())
        train_probabilities.extend(torch.sigmoid(logits).detach().cpu().numpy().ravel())
    train_loss=running_loss/len(train_loader.dataset)
    train_targets=np.asarray(train_targets)
    train_probabilities=np.asarray(train_probabilities)
    train_predictions=(train_probabilities>=0.5).astype(int)
    train_accuracy=accuracy_score(train_targets,train_predictions)
    train_auc=roc_auc_score(train_targets,train_probabilities)
    ar_dnn.eval()
    val_loss_total=0.0
    val_targets=[]
    val_probabilities=[]
    with torch.no_grad():
        for batch_x,batch_y in val_loader:
            batch_x=batch_x.to(device)
            batch_y=batch_y.to(device)
            logits=ar_dnn(batch_x)
            loss=criterion(logits,batch_y)
            val_loss_total+=loss.item()*batch_x.size(0)
            val_targets.extend(batch_y.cpu().numpy().ravel())
            val_probabilities.extend(torch.sigmoid(logits).cpu().numpy().ravel())
    val_loss=val_loss_total/len(val_loader.dataset)
    val_targets=np.asarray(val_targets)
    val_probabilities=np.asarray(val_probabilities)
    val_predictions=(val_probabilities>=0.5).astype(int)
    val_accuracy=accuracy_score(val_targets,val_predictions)
    val_balanced_accuracy=balanced_accuracy_score(val_targets,val_predictions)
    val_precision=precision_score(val_targets,val_predictions,zero_division=0)
    val_recall=recall_score(val_targets,val_predictions,zero_division=0)
    val_f1=f1_score(val_targets,val_predictions,zero_division=0)
    val_auc=roc_auc_score(val_targets,val_probabilities)
    scheduler.step(val_auc)
    val_dnn_score=0.5*val_auc+0.5*val_balanced_accuracy
    print(f"Epoch [{epoch+1:02d}/{EPOCHS_DNN}] | Train Loss: {train_loss:.6f} | Train Acc: {train_accuracy:.4f} | Train AUC: {train_auc:.4f} | Val Loss: {val_loss:.6f} | Val Acc: {val_accuracy:.4f} | Val BalAcc: {val_balanced_accuracy:.4f} | Val AUC: {val_auc:.4f} | Val F1: {val_f1:.4f}")
    dnn_history.append({"epoch":epoch+1,"train_loss":train_loss,"train_accuracy":train_accuracy,"train_auc":train_auc,"val_loss":val_loss,"val_accuracy":val_accuracy,"val_balanced_accuracy":val_balanced_accuracy,"val_precision":val_precision,"val_recall":val_recall,"val_f1":val_f1,"val_auc":val_auc})
    if val_dnn_score>best_dnn_auc:
        best_dnn_auc=val_dnn_score
        best_dnn_state=copy.deepcopy(ar_dnn.state_dict())
        torch.save(best_dnn_state,"AR_DNN_best_model.pth")
        dnn_counter=0
    else:
        dnn_counter+=1
        if dnn_counter>=dnn_patience:
            print("AR-DNN early stopping triggered.")
            break
if best_dnn_state is None:
    raise RuntimeError("AR-DNN training did not produce a valid model.")
ar_dnn.load_state_dict(best_dnn_state)
ardnn_train_time_s=time.perf_counter()-t_ardnn_start
pd.DataFrame(dnn_history).to_csv("AR_DNN_training_history.csv",index=False)
print("Best AR-DNN Validation ROC-AUC:",best_dnn_auc)
########################################################################################################################
# STEP 14 — FINAL EVALUATION FUNCTION
########################################################################################################################
print("\n"+"#"*120)
print("STEP 14 — FINAL EVALUATION")
print("#"*120)
def find_best_threshold(model,loader):
    model.eval()
    probs,targets=[],[]
    with torch.no_grad():
        for batch_x,batch_y in loader:
            batch_x=batch_x.to(device)
            p=torch.sigmoid(model(batch_x)).cpu().numpy().ravel()
            probs.extend(p)
            targets.extend(batch_y.numpy().ravel().astype(int))
    probs=np.asarray(probs)
    targets=np.asarray(targets)
    best_th=0.5
    best_score=-1.0
    for th in np.linspace(0.50,0.92,43):
        preds=(probs>=th).astype(int)
        score=0.75*f1_score(targets,preds,zero_division=0)+0.25*accuracy_score(targets,preds)
        if score>=best_score:
            best_score=score
            best_th=float(th)
    return best_th
def evaluate_model(model,loader,name,threshold=0.5):
    model.eval()
    probabilities=[]
    predictions=[]
    targets=[]
    with torch.no_grad():
        for batch_x,batch_y in loader:
            batch_x=batch_x.to(device)
            logits=model(batch_x)
            probs=torch.sigmoid(logits).cpu().numpy().ravel()
            preds=(probs>=threshold).astype(int)
            probabilities.extend(probs)
            predictions.extend(preds)
            targets.extend(batch_y.numpy().ravel().astype(int))
    targets=np.asarray(targets)
    predictions=np.asarray(predictions)
    probabilities=np.asarray(probabilities)
    cm=confusion_matrix(targets,predictions,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    accuracy=accuracy_score(targets,predictions)
    balanced_accuracy=balanced_accuracy_score(targets,predictions)
    precision=precision_score(targets,predictions,zero_division=0)
    recall=recall_score(targets,predictions,zero_division=0)
    f1=f1_score(targets,predictions,zero_division=0)
    roc_auc=roc_auc_score(targets,probabilities)
    fpr=fp/(fp+tn) if (fp+tn)>0 else np.nan
    fnr=fn/(fn+tp) if (fn+tp)>0 else np.nan
    print("\n"+"-"*120)
    print(name+" PERFORMANCE")
    print("-"*120)
    print("Samples          :",len(targets))
    print("Normal           :",np.sum(targets==0))
    print("Attack           :",np.sum(targets==1))
    print("Accuracy         :",f"{accuracy:.4f}")
    print("Balanced Accuracy:",f"{balanced_accuracy:.4f}")
    print("Precision        :",f"{precision:.4f}")
    print("Recall           :",f"{recall:.4f}")
    print("F1 Score         :",f"{f1:.4f}")
    print("ROC-AUC          :",f"{roc_auc:.4f}")
    print("FPR              :",f"{fpr:.4f}")
    print("FNR              :",f"{fnr:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("TN:",tn)
    print("FP:",fp)
    print("FN:",fn)
    print("TP:",tp)
    return {"Dataset":name,"Accuracy":accuracy,"Balanced_Accuracy":balanced_accuracy,"Precision":precision,"Recall":recall,"F1":f1,"ROC_AUC":roc_auc,"FPR":fpr,"FNR":fnr,"TN":tn,"FP":fp,"FN":fn,"TP":tp}
########################################################################################################################
# STEP 15 — ORIGINAL TRAINING DISTRIBUTION EVALUATION
########################################################################################################################
X_train_original_tensor=torch.tensor(X_train_mi,dtype=torch.float32)
y_train_original_tensor=torch.tensor(y_train,dtype=torch.float32).view(-1,1)
train_original_loader=DataLoader(TensorDataset(X_train_original_tensor,y_train_original_tensor),batch_size=DNN_BATCH_SIZE,shuffle=False,num_workers=0)
best_threshold=find_best_threshold(ar_dnn,val_loader)
print(f"Calibrated Validation Threshold: {best_threshold:.2f}")
train_results=evaluate_model(ar_dnn,train_original_loader,"TRAINING ORIGINAL",threshold=best_threshold)
val_results=evaluate_model(ar_dnn,val_loader,"VALIDATION",threshold=best_threshold)
test_results=evaluate_model(ar_dnn,test_loader,"TEST",threshold=best_threshold)
########################################################################################################################
# STEP 16 — FINAL RESULTS
########################################################################################################################
results_table=pd.DataFrame([train_results,val_results,test_results])
print("\n"+"#"*120)
print("FINAL AR-DNN PERFORMANCE SUMMARY")
print("#"*120)
print(results_table.to_string(index=False))
results_table.to_csv("AR_DNN_final_performance.csv",index=False)
########################################################################################################################
# STEP 17 — GENERATE FGSM ADVERSARIAL SAMPLES
########################################################################################################################
print("\n"+"#"*120)
print("STEP 17 — GENERATE FGSM ADVERSARIAL SAMPLES")
print("#"*120)
print(f"FGSM Parameters -> epsilon={FGSM_EPSILON}")
def generate_fgsm_samples(model,X_np,y_np,epsilon=FGSM_EPSILON,batch_size=1024):
    model.eval()
    adv_criterion=nn.BCEWithLogitsLoss()
    adv_batches=[]
    for start in range(0,len(X_np),batch_size):
        xb=torch.tensor(X_np[start:start+batch_size],dtype=torch.float32,device=device,requires_grad=True)
        yb=torch.tensor(y_np[start:start+batch_size],dtype=torch.float32,device=device).view(-1,1)
        logits=model(xb)
        loss=adv_criterion(logits,yb)
        grad=torch.autograd.grad(loss,xb)[0]
        x_adv=(xb+epsilon*grad.sign()).detach().cpu().numpy()
        adv_batches.append(x_adv)
    return np.concatenate(adv_batches,axis=0).astype(np.float32)
X_train_fgsm=generate_fgsm_samples(ar_dnn,X_train_smote,y_train_smote,epsilon=FGSM_EPSILON)
print("FGSM training samples shape:",X_train_fgsm.shape)
print("FGSM mean L_inf perturbation:",float(np.max(np.abs(X_train_fgsm-X_train_smote),axis=1).mean()))
########################################################################################################################
# STEP 18 — GENERATE PGD ADVERSARIAL SAMPLES
########################################################################################################################
print("\n"+"#"*120)
print("STEP 18 — GENERATE PGD ADVERSARIAL SAMPLES")
print("#"*120)
print(f"PGD Parameters -> epsilon={PGD_EPSILON}, alpha={PGD_ALPHA}, iterations={PGD_ITERATIONS}")
def generate_pgd_samples(model,X_np,y_np,epsilon=PGD_EPSILON,alpha=PGD_ALPHA,iterations=PGD_ITERATIONS,batch_size=1024):
    model.eval()
    adv_criterion=nn.BCEWithLogitsLoss()
    adv_batches=[]
    for start in range(0,len(X_np),batch_size):
        x_orig=torch.tensor(X_np[start:start+batch_size],dtype=torch.float32,device=device)
        yb=torch.tensor(y_np[start:start+batch_size],dtype=torch.float32,device=device).view(-1,1)
        x_adv=(x_orig+torch.empty_like(x_orig).uniform_(-epsilon,epsilon)).detach()
        for _ in range(iterations):
            x_adv.requires_grad_(True)
            logits=model(x_adv)
            loss=adv_criterion(logits,yb)
            grad=torch.autograd.grad(loss,x_adv)[0]
            with torch.no_grad():
                x_adv=x_adv+alpha*grad.sign()
                delta=torch.clamp(x_adv-x_orig,min=-epsilon,max=epsilon)
                x_adv=(x_orig+delta).detach()
        adv_batches.append(x_adv.cpu().numpy())
    return np.concatenate(adv_batches,axis=0).astype(np.float32)
X_train_pgd=generate_pgd_samples(ar_dnn,X_train_smote,y_train_smote,epsilon=PGD_EPSILON,alpha=PGD_ALPHA,iterations=PGD_ITERATIONS)
print("PGD training samples shape:",X_train_pgd.shape)
print("PGD mean L_inf perturbation:",float(np.max(np.abs(X_train_pgd-X_train_smote),axis=1).mean()))
########################################################################################################################
# STEP 19 — ADVERSARIAL TRAINING (CLEAN + FGSM + PGD -> ADVERSARIALLY ROBUST AR-DNN)
########################################################################################################################
print("\n"+"#"*120)
print("STEP 19 — ADVERSARIAL TRAINING (CLEAN + FGSM + PGD)")
print("#"*120)
ar_dnn_robust=AR_DNN(input_features=X_train_smote.shape[1]).to(device)
ar_dnn_robust.load_state_dict(copy.deepcopy(ar_dnn.state_dict()))
adv_criterion=nn.BCEWithLogitsLoss()
adv_optimizer=torch.optim.AdamW(ar_dnn_robust.parameters(),lr=LEARNING_RATE_ADV_DNN,weight_decay=5e-3)
adv_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(adv_optimizer,T_max=EPOCHS_ADV_DNN,eta_min=1e-5)
best_robust_score=-np.inf
best_robust_state=None
robust_history=[]
y_adv_combined=np.concatenate([y_train_smote,y_train_smote,y_train_smote],axis=0)
t_adv_start=time.perf_counter()
for epoch in range(EPOCHS_ADV_DNN):
    if epoch>0 and epoch%3==0:
        X_train_fgsm=generate_fgsm_samples(ar_dnn_robust,X_train_smote,y_train_smote,epsilon=FGSM_EPSILON)
        X_train_pgd=generate_pgd_samples(ar_dnn_robust,X_train_smote,y_train_smote,epsilon=PGD_EPSILON,alpha=PGD_ALPHA,iterations=PGD_ITERATIONS)
    X_adv_combined=np.concatenate([X_train_smote,X_train_fgsm,X_train_pgd],axis=0)
    adv_train_loader=DataLoader(TensorDataset(torch.tensor(X_adv_combined,dtype=torch.float32),torch.tensor(y_adv_combined,dtype=torch.float32).view(-1,1)),batch_size=DNN_BATCH_SIZE,shuffle=True,num_workers=0)
    ar_dnn_robust.train()
    adv_running_loss=0.0
    for batch_x,batch_y in adv_train_loader:
        batch_x=batch_x.to(device)
        batch_y=batch_y.to(device)
        adv_optimizer.zero_grad()
        logits=ar_dnn_robust(batch_x)
        loss=adv_criterion(logits,batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ar_dnn_robust.parameters(),1.0)
        adv_optimizer.step()
        adv_running_loss+=loss.item()*batch_x.size(0)
    adv_scheduler.step()
    adv_train_loss=adv_running_loss/len(adv_train_loader.dataset)
    X_val_pgd=generate_pgd_samples(ar_dnn_robust,X_val_mi,y_val,epsilon=PGD_EPSILON,alpha=PGD_ALPHA,iterations=PGD_ITERATIONS)
    ar_dnn_robust.eval()
    with torch.no_grad():
        val_clean_probs=torch.sigmoid(ar_dnn_robust(torch.tensor(X_val_mi,dtype=torch.float32,device=device))).cpu().numpy().ravel()
        val_pgd_probs=torch.sigmoid(ar_dnn_robust(torch.tensor(X_val_pgd,dtype=torch.float32,device=device))).cpu().numpy().ravel()
    val_clean_auc=roc_auc_score(y_val,val_clean_probs)
    val_pgd_auc=roc_auc_score(y_val,val_pgd_probs)
    val_clean_acc=accuracy_score(y_val,(val_clean_probs>=0.5).astype(int))
    val_pgd_acc=accuracy_score(y_val,(val_pgd_probs>=0.5).astype(int))
    combined_score=0.5*val_clean_auc+0.5*val_pgd_auc
    print(f"Adv Epoch [{epoch+1:02d}/{EPOCHS_ADV_DNN}] | Loss: {adv_train_loss:.6f} | Val Clean Acc: {val_clean_acc:.4f} | Val Clean AUC: {val_clean_auc:.4f} | Val PGD Acc: {val_pgd_acc:.4f} | Val PGD AUC: {val_pgd_auc:.4f}")
    robust_history.append({"epoch":epoch+1,"train_loss":adv_train_loss,"val_clean_acc":val_clean_acc,"val_clean_auc":val_clean_auc,"val_pgd_acc":val_pgd_acc,"val_pgd_auc":val_pgd_auc})
    if combined_score>best_robust_score:
        best_robust_score=combined_score
        best_robust_state=copy.deepcopy(ar_dnn_robust.state_dict())
        torch.save(best_robust_state,"AR_DNN_robust_model.pth")
if best_robust_state is None:
    raise RuntimeError("Adversarial training did not produce a valid model.")
ar_dnn_robust.load_state_dict(best_robust_state)
adv_train_time_s=time.perf_counter()-t_adv_start
pd.DataFrame(robust_history).to_csv("AR_DNN_robust_training_history.csv",index=False)
robust_threshold=find_best_threshold(ar_dnn_robust,val_loader)
print(f"Calibrated Robust AR-DNN Validation Threshold: {robust_threshold:.2f}")
robust_train_results=evaluate_model(ar_dnn_robust,train_original_loader,"ROBUST TRAINING ORIGINAL",threshold=robust_threshold)
robust_val_results=evaluate_model(ar_dnn_robust,val_loader,"ROBUST VALIDATION",threshold=robust_threshold)
robust_test_results=evaluate_model(ar_dnn_robust,test_loader,"ROBUST TEST",threshold=robust_threshold)
robust_perf_table=pd.DataFrame([robust_train_results,robust_val_results,robust_test_results])
print("\n"+"#"*120)
print("ADVERSARIALLY ROBUST AR-DNN CLEAN PERFORMANCE SUMMARY")
print("#"*120)
print(robust_perf_table.to_string(index=False))
robust_perf_table.to_csv("AR_DNN_robust_performance.csv",index=False)
########################################################################################################################
# STEP 20 — TEST ADVERSARIAL ROBUSTNESS SEPARATELY (CLEAN, FGSM, PGD)
########################################################################################################################
print("\n"+"#"*120)
print("STEP 20 — TEST ADVERSARIAL ROBUSTNESS (CLEAN vs FGSM vs PGD)")
print("#"*120)
def evaluate_adversarial_suite(model,X_test_np,y_test_np,threshold,model_label):
    model.eval()
    X_test_fgsm=generate_fgsm_samples(model,X_test_np,y_test_np,epsilon=FGSM_EPSILON)
    X_test_pgd=generate_pgd_samples(model,X_test_np,y_test_np,epsilon=PGD_EPSILON,alpha=PGD_ALPHA,iterations=PGD_ITERATIONS)
    conditions=[("Clean",X_test_np),(f"FGSM (eps={FGSM_EPSILON})",X_test_fgsm),(f"PGD (eps={PGD_EPSILON}, alpha={PGD_ALPHA}, iters={PGD_ITERATIONS})",X_test_pgd)]
    suite_rows=[]
    clean_acc=None
    clean_correct_mask=None
    for cond_name,X_cond in conditions:
        with torch.no_grad():
            probs=torch.sigmoid(model(torch.tensor(X_cond,dtype=torch.float32,device=device))).cpu().numpy().ravel()
        preds=(probs>=threshold).astype(int)
        acc=accuracy_score(y_test_np,preds)
        bal_acc=balanced_accuracy_score(y_test_np,preds)
        prec=precision_score(y_test_np,preds,zero_division=0)
        rec=recall_score(y_test_np,preds,zero_division=0)
        f1=f1_score(y_test_np,preds,zero_division=0)
        auc=roc_auc_score(y_test_np,probs)
        cm=confusion_matrix(y_test_np,preds,labels=[0,1])
        tn,fp,fn,tp=cm.ravel()
        if cond_name=="Clean":
            clean_acc=acc
            clean_correct_mask=(preds==y_test_np)
            acc_deg=0.0
            asr=0.0
            rob_rate=1.0
        else:
            acc_deg=clean_acc-acc
            asr=float(np.mean(preds[clean_correct_mask]!=y_test_np[clean_correct_mask])) if np.any(clean_correct_mask) else 0.0
            rob_rate=acc/clean_acc if clean_acc>0 else 0.0
        suite_rows.append({"Model":model_label,"Condition":cond_name,"Accuracy":acc,"Balanced_Accuracy":bal_acc,"Precision":prec,"Recall":rec,"F1":f1,"ROC_AUC":auc,"Accuracy_Degradation":acc_deg,"Attack_Success_Rate":asr,"Robustness_Rate":rob_rate,"TN":tn,"FP":fp,"FN":fn,"TP":tp})
    return pd.DataFrame(suite_rows)
clean_model_adv_df=evaluate_adversarial_suite(ar_dnn,X_test_mi,y_test,best_threshold,"Clean AR-DNN")
robust_model_adv_df=evaluate_adversarial_suite(ar_dnn_robust,X_test_mi,y_test,robust_threshold,"Adversarially Robust AR-DNN")
adv_robustness_table=pd.concat([clean_model_adv_df,robust_model_adv_df],ignore_index=True)
print("\nADVERSARIAL ROBUSTNESS TEST RESULTS:")
print(adv_robustness_table.to_string(index=False))
adv_robustness_table.to_csv("AR_DNN_adversarial_robustness.csv",index=False)
########################################################################################################################
# SAVE MODELS & METADATA FOR MULTI-AGENT AI
########################################################################################################################
torch.save(feature_model.state_dict(),"BMS_FCN_Transformer_final.pth")
torch.save(ar_dnn.state_dict(),"AR_DNN_final_model.pth")
torch.save(ar_dnn_robust.state_dict(),"AR_DNN_robust_final_model.pth")
train_meta.to_csv("train_window_metadata.csv",index=False)
val_meta.to_csv("validation_window_metadata.csv",index=False)
test_meta.to_csv("test_window_metadata.csv",index=False)
np.save("X_train_MI_features.npy",X_train_mi)
np.save("X_val_MI_features.npy",X_val_mi)
np.save("X_test_MI_features.npy",X_test_mi)
np.save("X_train_SMOTE_features.npy",X_train_smote)
np.save("y_train_SMOTE.npy",y_train_smote)
########################################################################################################################
# STEP 21–25 — MULTI-AGENT AI COORDINATION SYSTEM (BUILT FROM SAVED .pkl AND .pth ARTIFACTS)
########################################################################################################################
print("\n"+"#"*120)
print("STEP 21–25 — MULTI-AGENT AI COORDINATION SYSTEM")
print("#"*120)
loaded_scaler=joblib.load("bms_scaler.pkl")
loaded_mi_scaler=joblib.load("bms_mi_scaler.pkl")
loaded_selected_indices=np.load("selected_feature_indices.npy")
loaded_feature_model=BMS_FCN_Transformer_Classifier(input_features=len(FEATURE_COLS)).to(device)
loaded_feature_model.load_state_dict(torch.load("BMS_FCN_Transformer_best.pth",map_location=device))
loaded_feature_model.eval()
loaded_ar_dnn_clean=AR_DNN(input_features=len(loaded_selected_indices)).to(device)
loaded_ar_dnn_clean.load_state_dict(torch.load("AR_DNN_best_model.pth",map_location=device))
loaded_ar_dnn_clean.eval()
loaded_ar_dnn_robust=AR_DNN(input_features=len(loaded_selected_indices)).to(device)
loaded_ar_dnn_robust.load_state_dict(torch.load("AR_DNN_robust_model.pth",map_location=device))
loaded_ar_dnn_robust.eval()

class BatteryMonitoringAgent:
    KEY_ID_INDICES=[CAN_ID_LIST.index(cid) for cid in ["011E","013C","023B","024A","022C","022D","0259","031C"]]
    def __init__(self):
        self.normal_id_mean=None
        self.normal_id_std=None
        self.z_center=2.0
        self.z_scale=1.0
    def _compute_per_id_means(self,X_s):
        x_cont=X_s[:,:,:NUM_CONT_FEATURES]
        id_mask=X_s[:,:,NUM_CONT_FEATURES:]
        counts=np.maximum(id_mask.sum(axis=1,keepdims=True),1.0).transpose(0,2,1)
        id_means=np.einsum("nti,ntf->nif",id_mask,x_cont)/counts
        id_sq=np.einsum("nti,ntf->nif",id_mask,x_cont*x_cont)/counts
        id_stds=np.sqrt(np.maximum(id_sq-id_means*id_means,1e-6))
        combined=np.concatenate([id_means[:,self.KEY_ID_INDICES,:],id_stds[:,self.KEY_ID_INDICES,:]],axis=-1)
        return combined.reshape(len(X_s),-1)
    def fit(self,X_tr_s,y_tr,X_va_s,y_va):
        normal_feats=self._compute_per_id_means(X_tr_s[y_tr==0])
        self.normal_id_mean=normal_feats.mean(axis=0)
        self.normal_id_std=np.maximum(normal_feats.std(axis=0),0.25)
        val_z=self._raw_z_score(X_va_s)
        z_norm=float(np.percentile(val_z[y_va==0],85))
        z_atk=float(np.percentile(val_z[y_va==1],50))
        self.z_center=0.5*(z_norm+z_atk)
        self.z_scale=max((z_atk-z_norm)/2.0,0.25)
    def _raw_z_score(self,X_s):
        feats=self._compute_per_id_means(X_s)
        z=np.abs(feats-self.normal_id_mean)/self.normal_id_std
        return np.sort(z,axis=1)[:,-8:].mean(axis=1)
    def assess(self,X_s):
        z=self._raw_z_score(X_s)
        scores=1.0/(1.0+np.exp(-np.clip((z-self.z_center)/self.z_scale,-20.0,20.0)))
        statuses=(scores>=0.5).astype(int)
        return scores.astype(np.float32),statuses

class CyberattackDetectionAgent:
    def __init__(self,fcn_trans_model,sel_indices,mi_feat_scaler,ar_dnn_model):
        self.fcn_trans_model=fcn_trans_model
        self.selected_indices=sel_indices
        self.mi_feat_scaler=mi_feat_scaler
        self.ar_dnn_model=ar_dnn_model
    def extract_mi_scaled(self,X_s,batch_size=512):
        self.fcn_trans_model.eval()
        feats=[]
        with torch.no_grad():
            for st in range(0,len(X_s),batch_size):
                bx=torch.tensor(X_s[st:st+batch_size],dtype=torch.float32,device=device)
                deep=self.fcn_trans_model.extract_features(bx).cpu().numpy()
                feats.append(deep[:,self.selected_indices])
        mi_raw=np.concatenate(feats,axis=0)
        return self.mi_feat_scaler.transform(mi_raw).astype(np.float32)
    def predict_proba(self,X_mi_s,batch_size=1024):
        self.ar_dnn_model.eval()
        probs=[]
        with torch.no_grad():
            for st in range(0,len(X_mi_s),batch_size):
                bx=torch.tensor(X_mi_s[st:st+batch_size],dtype=torch.float32,device=device)
                probs.append(torch.sigmoid(self.ar_dnn_model(bx)).cpu().numpy().ravel())
        return np.concatenate(probs,axis=0).astype(np.float32)

class AdversarialDefenseAgent:
    def __init__(self,ar_dnn_model,eps=FGSM_EPSILON):
        self.ar_dnn_model=ar_dnn_model
        self.eps=eps
    def evaluate_defense(self,X_mi_s,clean_probs,batch_size=1024):
        self.ar_dnn_model.eval()
        crit=nn.BCEWithLogitsLoss()
        pseudo_labels=(clean_probs>=0.5).astype(np.float32)
        adv_probs_list=[]
        for st in range(0,len(X_mi_s),batch_size):
            xb=torch.tensor(X_mi_s[st:st+batch_size],dtype=torch.float32,device=device,requires_grad=True)
            yb=torch.tensor(pseudo_labels[st:st+batch_size],dtype=torch.float32,device=device).view(-1,1)
            loss=crit(self.ar_dnn_model(xb),yb)
            grad=torch.autograd.grad(loss,xb)[0]
            with torch.no_grad():
                x_pert=xb+self.eps*grad.sign()
                adv_probs_list.append(torch.sigmoid(self.ar_dnn_model(x_pert)).cpu().numpy().ravel())
        adv_probs=np.concatenate(adv_probs_list,axis=0).astype(np.float32)
        prob_shift=np.abs(clean_probs-adv_probs)
        robustness_score=np.clip(1.0-prob_shift,0.0,1.0).astype(np.float32)
        defense_threat_score=(0.5*clean_probs+0.5*adv_probs).astype(np.float32)
        return robustness_score,defense_threat_score

class SecurityDecisionAgent:
    def __init__(self,weights=(0.05,0.70,0.25),threshold=0.50):
        self.weights=weights
        self.threshold=threshold
    def calibrate(self,bat_val,det_val,def_val,y_va):
        best_sc=-1.0
        best_w=self.weights
        best_th=self.threshold
        weight_candidates=[
            (0.02,0.78,0.20),
            (0.05,0.75,0.20),
            (0.05,0.70,0.25),
            (0.10,0.70,0.20),
            (0.10,0.65,0.25),
        ]
        for w in weight_candidates:
            fused=w[0]*bat_val+w[1]*det_val+w[2]*def_val
            for th in np.linspace(0.50,0.90,41):
                preds=(fused>=th).astype(int)
                sc=0.65*f1_score(y_va,preds,zero_division=0)+0.20*accuracy_score(y_va,preds)+0.15*precision_score(y_va,preds,zero_division=0)
                if sc>=best_sc:
                    best_sc=sc
                    best_w=w
                    best_th=float(th)
        self.weights=best_w
        self.threshold=best_th
    def decide(self,bat_scores,det_scores,def_scores):
        w1,w2,w3=self.weights
        t0=time.perf_counter()
        final_scores=(w1*bat_scores+w2*det_scores+w3*def_scores).astype(np.float32)
        final_preds=(final_scores>=self.threshold).astype(int)
        t1=time.perf_counter()
        a1=((bat_scores>=0.5).astype(int)==final_preds).astype(np.float32)
        a2=((det_scores>=self.threshold).astype(int)==final_preds).astype(np.float32)
        a3=((def_scores>=self.threshold).astype(int)==final_preds).astype(np.float32)
        agreement=((a1+a2+a3)/3.0).mean()
        coord_ms=(t1-t0)*1000.0
        comm_bytes_per_sample=3*4+1
        return final_scores,final_preds,float(agreement),float(coord_ms),comm_bytes_per_sample

battery_agent=BatteryMonitoringAgent()
battery_agent.fit(X_train_scaled,y_train,X_val_scaled,y_val)
joblib.dump(battery_agent,"battery_monitoring_agent.pkl")

detection_agent=CyberattackDetectionAgent(loaded_feature_model,loaded_selected_indices,loaded_mi_scaler,loaded_ar_dnn_robust)
defense_agent=AdversarialDefenseAgent(loaded_ar_dnn_robust,eps=FGSM_EPSILON)
decision_agent=SecurityDecisionAgent()

bat_val_scores,_=battery_agent.assess(X_val_scaled)
det_val_scores=detection_agent.predict_proba(X_val_mi)
rob_val_scores,def_val_scores=defense_agent.evaluate_defense(X_val_mi,det_val_scores)
decision_agent.calibrate(bat_val_scores,det_val_scores,def_val_scores,y_val)
joblib.dump(decision_agent,"security_decision_agent.pkl")
print(f"Calibrated Decision Fusion Weights (w1, w2, w3): {decision_agent.weights} | Threshold: {decision_agent.threshold:.2f}")

t_ma_start=time.perf_counter()
bat_test_scores,_=battery_agent.assess(X_test_scaled)
det_test_scores=detection_agent.predict_proba(X_test_mi)
rob_test_scores,def_test_scores=defense_agent.evaluate_defense(X_test_mi,det_test_scores)
ma_test_scores,ma_test_preds,test_agreement,coord_ms,comm_bytes=decision_agent.decide(bat_test_scores,det_test_scores,def_test_scores)
t_ma_total_ms=(time.perf_counter()-t_ma_start)*1000.0
ma_val_scores,ma_val_preds,val_agreement,_,_=decision_agent.decide(bat_val_scores,det_val_scores,def_val_scores)

def compute_metrics_row(name,y_true,probs,preds):
    tn,fp,fn,tp=confusion_matrix(y_true,preds,labels=[0,1]).ravel()
    return {
        "Model":name,
        "Accuracy":accuracy_score(y_true,preds),
        "Balanced_Accuracy":balanced_accuracy_score(y_true,preds),
        "Precision":precision_score(y_true,preds,zero_division=0),
        "Recall":recall_score(y_true,preds,zero_division=0),
        "F1":f1_score(y_true,preds,zero_division=0),
        "ROC_AUC":roc_auc_score(y_true,probs),
        "FPR":fp/(fp+tn) if (fp+tn)>0 else 0.0,
        "FNR":fn/(fn+tp) if (fn+tp)>0 else 0.0,
        "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp),
    }

ma_val_row=compute_metrics_row("Multi-Agent AI (Validation)",y_val,ma_val_scores,ma_val_preds)
ma_test_row=compute_metrics_row("Multi-Agent AI (Test)",y_test,ma_test_scores,ma_test_preds)
print("\nMulti-Agent AI Coordination Metrics:")
print(pd.DataFrame([ma_val_row,ma_test_row]).to_string(index=False))
print(f"Agent Mean Robustness Score (Test): {rob_test_scores.mean():.4f}")
print(f"Agent Decision Agreement (Test):    {test_agreement:.4f}")
print(f"Fusion Coordination Time (Test):    {coord_ms:.4f} ms total ({coord_ms/len(y_test):.6f} ms/sample)")
print(f"End-to-End Multi-Agent Latency:     {t_ma_total_ms/len(y_test):.4f} ms/sample | Comm Overhead: {comm_bytes} bytes/sample")

########################################################################################################################
# STEP 26 — FINAL END-TO-END DETECTION DEMONSTRATION
########################################################################################################################
print("\n"+"#"*120)
print("STEP 26 — FINAL END-TO-END SECURITY DECISION SAMPLES")
print("#"*120)
sample_indices=[
    int(np.where(y_test==0)[0][0]),
    int(np.where(y_test==0)[0][100]),
    int(np.where(y_test==1)[0][0]),
    int(np.where(y_test==1)[0][200]),
]
for idx in sample_indices:
    label_str="Cyberattack" if ma_test_preds[idx]==1 else "Normal"
    true_str="Cyberattack" if y_test[idx]==1 else "Normal"
    print(f"Sample {idx:5d} ({test_meta.iloc[idx]['attack']:9s} / {test_meta.iloc[idx]['signal']:10s}) | Battery={bat_test_scores[idx]:.3f} | Detection={det_test_scores[idx]:.3f} | DefenseRob={rob_test_scores[idx]:.3f} | Fused={ma_test_scores[idx]:.3f} -> Decision={label_str:11s} (True={true_str})")

########################################################################################################################
# STEP 27 — ATTACK-TYPE AND TARGET-SIGNAL ANALYSIS
########################################################################################################################
print("\n"+"#"*120)
print("STEP 27 — ATTACK-TYPE AND TARGET-SIGNAL ANALYSIS (TEST SET)")
print("#"*120)
test_analysis_df=test_meta.copy()
test_analysis_df["pred"]=ma_test_preds
test_analysis_df["prob"]=ma_test_scores
test_analysis_df["correct"]=(test_analysis_df["pred"]==test_analysis_df["attack_label"]).astype(int)

attack_rows=[]
for atk_name in ["Normal","Bias","Fuzzy","Geometric","Surge"]:
    sub=test_analysis_df[test_analysis_df["attack"]==atk_name]
    attack_rows.append({"Attack_Type":atk_name,"Samples":len(sub),"Correct":int(sub["correct"].sum()),"Detection_Accuracy":float(sub["correct"].mean()) if len(sub)>0 else 0.0,"Mean_Score":float(sub["prob"].mean()) if len(sub)>0 else 0.0})
attack_type_table=pd.DataFrame(attack_rows)
print("\nAttack-Type Detection Accuracy:")
print(attack_type_table.to_string(index=False))
attack_type_table.to_csv("attack_type_analysis.csv",index=False)

signal_rows=[]
for sig_name in ["BatVolt","SoC","Temp","Tq_Command"]:
    sub=test_analysis_df[(test_analysis_df["signal"]==sig_name)&(test_analysis_df["attack_label"]==1)]
    sub_all=test_analysis_df[test_analysis_df["signal"]==sig_name]
    signal_rows.append({"Target_Signal":sig_name,"Attack_Samples":len(sub),"Attack_Detection_Accuracy":float(sub["correct"].mean()) if len(sub)>0 else 0.0,"All_Samples":len(sub_all),"Overall_Signal_Accuracy":float(sub_all["correct"].mean()) if len(sub_all)>0 else 0.0})
target_signal_table=pd.DataFrame(signal_rows)
print("\nTarget-Signal Detection Accuracy:")
print(target_signal_table.to_string(index=False))
target_signal_table.to_csv("target_signal_analysis.csv",index=False)

########################################################################################################################
# STEP 28 — BASELINE MODEL COMPARISON
########################################################################################################################
print("\n"+"#"*120)
print("STEP 28 — BASELINE MODEL COMPARISON (SAME TRAIN / VAL / TEST SPLIT)")
print("#"*120)
def train_and_benchmark_torch_model(model,name,X_tr,y_tr,X_va,y_va,X_te,y_te,epochs=BASELINE_EPOCHS,lr=BASELINE_LR):
    model=model.to(device)
    n_params=sum(p.numel() for p in model.parameters())
    crit=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.5],dtype=torch.float32,device=device))
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-3)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-5)
    tr_loader=DataLoader(TensorDataset(torch.tensor(X_tr,dtype=torch.float32),torch.tensor(y_tr,dtype=torch.float32)),batch_size=BATCH_SIZE,shuffle=True,num_workers=0)
    va_loader=DataLoader(TensorDataset(torch.tensor(X_va,dtype=torch.float32),torch.tensor(y_va,dtype=torch.float32)),batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
    te_loader=DataLoader(TensorDataset(torch.tensor(X_te,dtype=torch.float32),torch.tensor(y_te,dtype=torch.float32)),batch_size=BATCH_SIZE,shuffle=False,num_workers=0)
    best_score=-1.0
    best_state=None
    t_train_start=time.perf_counter()
    for _ in range(epochs):
        model.train()
        for bx,by in tr_loader:
            bx,by=bx.to(device),by.to(device)
            opt.zero_grad()
            loss=crit(model(bx).squeeze(-1),by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        sched.step()
        model.eval()
        vp=[]
        with torch.no_grad():
            for bx,_ in va_loader:
                vp.append(torch.sigmoid(model(bx.to(device)).squeeze(-1)).cpu().numpy())
        vp=np.concatenate(vp)
        sc=0.5*roc_auc_score(y_va,vp)+0.5*f1_score(y_va,(vp>=0.5).astype(int),zero_division=0)
        if sc>best_score:
            best_score=sc
            best_state=copy.deepcopy(model.state_dict())
    train_time_s=time.perf_counter()-t_train_start
    model.load_state_dict(best_state)
    model.eval()
    vp=[]
    with torch.no_grad():
        for bx,_ in va_loader:
            vp.append(torch.sigmoid(model(bx.to(device)).squeeze(-1)).cpu().numpy())
    vp=np.concatenate(vp)
    best_th=0.5
    best_th_sc=-1.0
    for th in np.linspace(0.35,0.85,51):
        pr=(vp>=th).astype(int)
        sc=0.8*f1_score(y_va,pr,zero_division=0)+0.2*accuracy_score(y_va,pr)
        if sc>best_th_sc:
            best_th_sc=sc
            best_th=float(th)
    tracemalloc.start()
    t_inf_start=time.perf_counter()
    tp_list=[]
    with torch.no_grad():
        for bx,_ in te_loader:
            tp_list.append(torch.sigmoid(model(bx.to(device)).squeeze(-1)).cpu().numpy())
    inf_time_s=time.perf_counter()-t_inf_start
    _,peak_mem_bytes=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tp=np.concatenate(tp_list)
    preds=(tp>=best_th).astype(int)
    row=compute_metrics_row(name,y_te,tp,preds)
    comp={
        "Model":name,
        "Training_Time_s":round(train_time_s,2),
        "Inference_Latency_ms_per_sample":round((inf_time_s*1000.0)/len(y_te),4),
        "Memory_MB":round((peak_mem_bytes/(1024*1024))+(n_params*4/(1024*1024)),2),
        "Parameters":int(n_params),
        "Throughput_samples_per_sec":round(len(y_te)/max(inf_time_s,1e-6),1),
    }
    print(f"  {name:30s} | Acc={row['Accuracy']:.4f} Prec={row['Precision']:.4f} Rec={row['Recall']:.4f} F1={row['F1']:.4f} AUC={row['ROC_AUC']:.4f} | Train={train_time_s:.1f}s")
    return row,comp,model,best_th,tp,preds

class BaselineDNN(nn.Module):
    def __init__(self,in_features=len(FEATURE_COLS)):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(in_features*2,256),nn.BatchNorm1d(256),nn.GELU(),nn.Dropout(0.25),nn.Linear(256,128),nn.BatchNorm1d(128),nn.GELU(),nn.Dropout(0.25),nn.Linear(128,1))
    def forward(self,x):
        return self.net(torch.cat([x.mean(dim=1),x.std(dim=1)],dim=1))

class BaselineCNN(nn.Module):
    def __init__(self,in_features=len(FEATURE_COLS)):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(in_features,64,3,padding=1),nn.BatchNorm1d(64),nn.GELU(),nn.MaxPool1d(2),nn.Conv1d(64,128,3,padding=1),nn.BatchNorm1d(128),nn.GELU(),nn.AdaptiveAvgPool1d(1))
        self.fc=nn.Sequential(nn.Linear(128,64),nn.GELU(),nn.Dropout(0.25),nn.Linear(64,1))
    def forward(self,x):
        return self.fc(self.conv(x.transpose(1,2)).squeeze(-1))

class BaselineLSTM(nn.Module):
    def __init__(self,in_features=len(FEATURE_COLS)):
        super().__init__()
        self.lstm=nn.LSTM(in_features,64,num_layers=1,batch_first=True)
        self.fc=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Dropout(0.25),nn.Linear(64,1))
    def forward(self,x):
        out,_=self.lstm(x)
        return self.fc(out[:,-1,:])

class BaselineBiLSTM(nn.Module):
    def __init__(self,in_features=len(FEATURE_COLS)):
        super().__init__()
        self.bilstm=nn.LSTM(in_features,48,num_layers=1,batch_first=True,bidirectional=True)
        self.fc=nn.Sequential(nn.Linear(96,64),nn.GELU(),nn.Dropout(0.25),nn.Linear(64,1))
    def forward(self,x):
        out,_=self.bilstm(x)
        return self.fc(out.mean(dim=1))

class BaselineTransformer(nn.Module):
    def __init__(self,in_features=len(FEATURE_COLS)):
        super().__init__()
        self.proj=nn.Linear(in_features,64)
        self.pool_seq=nn.AvgPool1d(2)
        enc=nn.TransformerEncoderLayer(d_model=64,nhead=4,dim_feedforward=128,dropout=0.2,activation="gelu",batch_first=True)
        self.enc=nn.TransformerEncoder(enc,num_layers=2)
        self.fc=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Dropout(0.25),nn.Linear(64,1))
    def forward(self,x):
        h=self.pool_seq(self.proj(x).transpose(1,2)).transpose(1,2)
        return self.fc(self.enc(h).mean(dim=1))

def evaluate_seq_adversarial(model,X_te_s,y_te,clean_preds,threshold):
    model.eval()
    crit=nn.BCEWithLogitsLoss()
    def _gen_seq_fgsm():
        outs=[]
        for st in range(0,len(X_te_s),BATCH_SIZE):
            xb=torch.tensor(X_te_s[st:st+BATCH_SIZE],dtype=torch.float32,device=device,requires_grad=True)
            yb=torch.tensor(y_te[st:st+BATCH_SIZE],dtype=torch.float32,device=device)
            loss=crit(model(xb).squeeze(-1),yb)
            g=torch.autograd.grad(loss,xb)[0]
            g[:,:,NUM_CONT_FEATURES:]=0.0
            outs.append((xb+FGSM_EPSILON*g.sign()).detach().cpu().numpy())
        return np.concatenate(outs,axis=0)
    def _gen_seq_pgd():
        outs=[]
        for st in range(0,len(X_te_s),BATCH_SIZE):
            x0=torch.tensor(X_te_s[st:st+BATCH_SIZE],dtype=torch.float32,device=device)
            yb=torch.tensor(y_te[st:st+BATCH_SIZE],dtype=torch.float32,device=device)
            noise=torch.zeros_like(x0)
            noise[:,:,:NUM_CONT_FEATURES].uniform_(-PGD_EPSILON,PGD_EPSILON)
            xa=(x0+noise).detach()
            for _ in range(PGD_ITERATIONS):
                xa.requires_grad_(True)
                loss=crit(model(xa).squeeze(-1),yb)
                g=torch.autograd.grad(loss,xa)[0]
                g[:,:,NUM_CONT_FEATURES:]=0.0
                with torch.no_grad():
                    xa=xa+PGD_ALPHA*g.sign()
                    delta=torch.clamp(xa-x0,min=-PGD_EPSILON,max=PGD_EPSILON)
                    delta[:,:,NUM_CONT_FEATURES:]=0.0
                    xa=(x0+delta).detach()
            outs.append(xa.cpu().numpy())
        return np.concatenate(outs,axis=0)
    def _eval_arr(X_arr):
        ps=[]
        with torch.no_grad():
            for st in range(0,len(X_arr),BATCH_SIZE):
                ps.append(torch.sigmoid(model(torch.tensor(X_arr[st:st+BATCH_SIZE],dtype=torch.float32,device=device)).squeeze(-1)).cpu().numpy())
        pr=(np.concatenate(ps)>=threshold).astype(int)
        return pr
    clean_ok=(clean_preds==y_te)
    clean_acc=float(accuracy_score(y_te,clean_preds))
    fgsm_preds=_eval_arr(_gen_seq_fgsm())
    pgd_preds=_eval_arr(_gen_seq_pgd())
    fgsm_acc=float(accuracy_score(y_te,fgsm_preds))
    pgd_acc=float(accuracy_score(y_te,pgd_preds))
    fgsm_asr=float(np.mean(fgsm_preds[clean_ok]!=y_te[clean_ok])) if np.any(clean_ok) else 0.0
    pgd_asr=float(np.mean(pgd_preds[clean_ok]!=y_te[clean_ok])) if np.any(clean_ok) else 0.0
    return {"Clean_Acc":clean_acc,"FGSM_Acc":fgsm_acc,"PGD_Acc":pgd_acc,"FGSM_ASR":fgsm_asr,"PGD_ASR":pgd_asr}

baseline_rows=[]
comp_rows=[]
model_curves={}
adv_compare_rows=[]
for b_name,b_model in [("CNN",BaselineCNN()),("LSTM",BaselineLSTM()),("BiLSTM",BaselineBiLSTM()),("Transformer",BaselineTransformer()),("DNN",BaselineDNN())]:
    row,comp,trained_b_model,b_th,b_probs,b_preds=train_and_benchmark_torch_model(b_model,b_name,X_train_scaled,y_train,X_val_scaled,y_val,X_test_scaled,y_test)
    baseline_rows.append(row)
    comp_rows.append(comp)
    model_curves[b_name]=(b_probs,b_preds)
    b_adv=evaluate_seq_adversarial(trained_b_model,X_test_scaled,y_test,b_preds,b_th)
    b_adv["Model"]=b_name
    adv_compare_rows.append(b_adv)

tracemalloc.start()
t_ardnn_inf_start=time.perf_counter()
te_mi_eval=detection_agent.extract_mi_scaled(X_test_scaled,batch_size=512)
ar_dnn_test_probs=detection_agent.predict_proba(te_mi_eval)
t_ardnn_inf=time.perf_counter()-t_ardnn_inf_start
_,ar_dnn_peak_mem=tracemalloc.get_traced_memory()
tracemalloc.stop()

ar_preds=(ar_dnn_test_probs>=robust_threshold).astype(int)
proposed_ardnn_row=compute_metrics_row("Proposed AR-DNN",y_test,ar_dnn_test_probs,ar_preds)
proposed_ma_row=compute_metrics_row("Proposed AR-DNN + Multi-Agent AI",y_test,ma_test_scores,ma_test_preds)
baseline_rows.extend([proposed_ardnn_row,proposed_ma_row])
model_curves["Proposed AR-DNN"]=(ar_dnn_test_probs,ar_preds)
model_curves["Proposed AR-DNN + Multi-Agent AI"]=(ma_test_scores,ma_test_preds)
rob_clean_r=robust_model_adv_df[robust_model_adv_df["Condition"]=="Clean"].iloc[0]
rob_fgsm_r=robust_model_adv_df[robust_model_adv_df["Condition"].str.startswith("FGSM")].iloc[0]
rob_pgd_r=robust_model_adv_df[robust_model_adv_df["Condition"].str.startswith("PGD")].iloc[0]
adv_compare_rows.append({"Model":"Proposed AR-DNN","Clean_Acc":float(rob_clean_r["Accuracy"]),"FGSM_Acc":float(rob_fgsm_r["Accuracy"]),"PGD_Acc":float(rob_pgd_r["Accuracy"]),"FGSM_ASR":float(rob_fgsm_r["Attack_Success_Rate"]),"PGD_ASR":float(rob_pgd_r["Attack_Success_Rate"])})

total_proposed_params=sum(p.numel() for p in loaded_feature_model.parameters())+sum(p.numel() for p in loaded_ar_dnn_robust.parameters())
total_proposed_train_s=fcn_train_time_s+ardnn_train_time_s+adv_train_time_s
comp_rows.append({"Model":"Proposed AR-DNN","Training_Time_s":round(total_proposed_train_s,2),"Inference_Latency_ms_per_sample":round((t_ardnn_inf*1000.0)/len(y_test),4),"Memory_MB":round((ar_dnn_peak_mem/(1024*1024))+(total_proposed_params*4/(1024*1024)),2),"Parameters":int(total_proposed_params),"Throughput_samples_per_sec":round(len(y_test)/max(t_ardnn_inf,1e-6),1)})

tracemalloc.start()
t_ma_e2e_start=time.perf_counter()
_b_sc,_=battery_agent.assess(X_test_scaled)
_mi=detection_agent.extract_mi_scaled(X_test_scaled,batch_size=512)
_d_sc=detection_agent.predict_proba(_mi)
_,_df_sc=defense_agent.evaluate_defense(_mi,_d_sc)
_,_,_,_,_=decision_agent.decide(_b_sc,_d_sc,_df_sc)
t_ma_e2e=time.perf_counter()-t_ma_e2e_start
_,ma_peak_mem=tracemalloc.get_traced_memory()
tracemalloc.stop()
comp_rows.append({"Model":"Proposed AR-DNN + Multi-Agent AI","Training_Time_s":round(total_proposed_train_s,2),"Inference_Latency_ms_per_sample":round((t_ma_e2e*1000.0)/len(y_test),4),"Memory_MB":round((ma_peak_mem/(1024*1024))+(total_proposed_params*4/(1024*1024)),2),"Parameters":int(total_proposed_params),"Throughput_samples_per_sec":round(len(y_test)/max(t_ma_e2e,1e-6),1)})

baseline_table=pd.DataFrame(baseline_rows)
print("\nBASELINE COMPARISON TABLE (TEST SET):")
print(baseline_table[["Model","Accuracy","Precision","Recall","F1","ROC_AUC"]].to_string(index=False))
baseline_table.to_csv("baseline_comparison_results.csv",index=False)

########################################################################################################################
# STEP 29 — ABLATION STUDY
########################################################################################################################
print("\n"+"#"*120)
print("STEP 29 — ABLATION STUDY")
print("#"*120)
class AblationNoFCN(nn.Module):
    def __init__(self,num_ids=len(CAN_ID_LIST),num_cont=NUM_CONT_FEATURES,d_model=64):
        super().__init__()
        self.num_cont=num_cont
        self.id_proj=nn.Sequential(nn.Linear(num_cont*2,d_model),nn.LayerNorm(d_model),nn.GELU(),nn.Dropout(0.15))
        self.id_pos_emb=nn.Parameter(torch.randn(1,num_ids,d_model)*0.02)
        enc=nn.TransformerEncoderLayer(d_model=d_model,nhead=4,dim_feedforward=128,dropout=0.15,activation="gelu",batch_first=True)
        self.transformer=nn.TransformerEncoder(enc,num_layers=2)
        self.tok=nn.Linear(d_model,24)
        self.head=nn.Sequential(nn.Linear(num_ids*24,128),nn.GELU(),nn.Dropout(0.25),nn.Linear(128,1))
    def forward(self,x):
        id_mask=x[:,:,self.num_cont:]
        x_cont=x[:,:,:self.num_cont]
        counts=id_mask.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        rm=torch.bmm(id_mask.transpose(1,2),x_cont)/counts
        rsq=torch.bmm(id_mask.transpose(1,2),x_cont*x_cont)/counts
        rstd=torch.sqrt((rsq-rm*rm).clamp(min=1e-6))
        toks=self.transformer(self.id_proj(torch.cat([rm,rstd],dim=-1))+self.id_pos_emb)
        return self.head(self.tok(toks).reshape(x.size(0),-1))

class AblationNoTransformer(nn.Module):
    def __init__(self,input_features=len(FEATURE_COLS),num_ids=len(CAN_ID_LIST),num_cont=NUM_CONT_FEATURES,fcn_channels=64):
        super().__init__()
        self.num_cont=num_cont
        self.fcn=nn.Sequential(nn.Conv1d(input_features,64,1),nn.BatchNorm1d(64),nn.GELU(),nn.Conv1d(64,fcn_channels,1),nn.BatchNorm1d(fcn_channels),nn.GELU())
        self.id_proj=nn.Sequential(nn.Linear(fcn_channels*2+num_cont*2,24),nn.LayerNorm(24),nn.GELU())
        self.head=nn.Sequential(nn.Linear(num_ids*24,128),nn.GELU(),nn.Dropout(0.25),nn.Linear(128,1))
    def forward(self,x):
        id_mask=x[:,:,self.num_cont:]
        x_cont=x[:,:,:self.num_cont]
        h=self.fcn(x.transpose(1,2)).transpose(1,2)
        counts=id_mask.sum(dim=1).clamp(min=1.0).unsqueeze(-1)
        im=torch.bmm(id_mask.transpose(1,2),h)/counts
        isq=torch.bmm(id_mask.transpose(1,2),h*h)/counts
        istd=torch.sqrt((isq-im*im).clamp(min=1e-6))
        rm=torch.bmm(id_mask.transpose(1,2),x_cont)/counts
        rsq=torch.bmm(id_mask.transpose(1,2),x_cont*x_cont)/counts
        rstd=torch.sqrt((rsq-rm*rm).clamp(min=1e-6))
        return self.head(self.id_proj(torch.cat([im,istd,rm,rstd],dim=-1)).reshape(x.size(0),-1))

ablation_rows=[]
row_complete=dict(proposed_ma_row)
row_complete["Configuration"]="Proposed complete"
row_complete["Removed_Component"]="None"
ablation_rows.append(row_complete)

row_a,_,_,_,_,_=train_and_benchmark_torch_model(AblationNoFCN(),"Model-A (No 1D-FCN)",X_train_scaled,y_train,X_val_scaled,y_val,X_test_scaled,y_test)
row_a["Configuration"]="Without 1D-FCN"
row_a["Removed_Component"]="Local feature extraction"
ablation_rows.append(row_a)

row_b,_,_,_,_,_=train_and_benchmark_torch_model(AblationNoTransformer(),"Model-B (No Transformer)",X_train_scaled,y_train,X_val_scaled,y_val,X_test_scaled,y_test)
row_b["Configuration"]="Without Transformer"
row_b["Removed_Component"]="Temporal attention"
ablation_rows.append(row_b)

all_scaler=StandardScaler()
X_train_all_s=all_scaler.fit_transform(X_train_deep).astype(np.float32)
X_val_all_s=all_scaler.transform(X_val_deep).astype(np.float32)
X_test_all_s=all_scaler.transform(X_test_deep).astype(np.float32)
row_c,_,_,_,_,_=train_and_benchmark_torch_model(AR_DNN(input_features=X_train_all_s.shape[1]),"Model-C (No MI)",X_train_all_s,y_train,X_val_all_s,y_val,X_test_all_s,y_test,epochs=15,lr=1e-3)
row_c["Configuration"]="Without MI"
row_c["Removed_Component"]="Feature selection"
ablation_rows.append(row_c)

det_clean_agent=CyberattackDetectionAgent(loaded_feature_model,loaded_selected_indices,loaded_mi_scaler,loaded_ar_dnn_clean)
def_clean_agent=AdversarialDefenseAgent(loaded_ar_dnn_clean,eps=FGSM_EPSILON)
dec_clean_agent=SecurityDecisionAgent()
d_val_c=det_clean_agent.predict_proba(X_val_mi)
_,df_val_c=def_clean_agent.evaluate_defense(X_val_mi,d_val_c)
dec_clean_agent.calibrate(bat_val_scores,d_val_c,df_val_c,y_val)
d_te_c=det_clean_agent.predict_proba(X_test_mi)
_,df_te_c=def_clean_agent.evaluate_defense(X_test_mi,d_te_c)
s_d,p_d,_,_,_=dec_clean_agent.decide(bat_test_scores,d_te_c,df_te_c)
row_d=compute_metrics_row("Model-D (No Adv Training)",y_test,s_d,p_d)
row_d["Configuration"]="Without FGSM/PGD training"
row_d["Removed_Component"]="Adversarial training"
ablation_rows.append(row_d)

row_e=dict(proposed_ardnn_row)
row_e["Configuration"]="Without Multi-Agent AI"
row_e["Removed_Component"]="Agent coordination"
ablation_rows.append(row_e)

ablation_table=pd.DataFrame(ablation_rows)
print("\nABLATION STUDY TABLE (TEST SET):")
print(ablation_table[["Configuration","Removed_Component","Accuracy","Precision","Recall","F1","ROC_AUC"]].to_string(index=False))
ablation_table.to_csv("ablation_study_results.csv",index=False)

########################################################################################################################
# STEP 30 — COMPUTATIONAL EVALUATION
########################################################################################################################
print("\n"+"#"*120)
print("STEP 30 — COMPUTATIONAL EVALUATION")
print("#"*120)
comp_table=pd.DataFrame(comp_rows)
print(comp_table.to_string(index=False))
comp_table.to_csv("computational_evaluation.csv",index=False)
########################################################################################################################
# STEP 31 — EXPORT TABLES 3–8 TO EXCEL (BMS_IDS_Results_Tables.xlsx)
########################################################################################################################
print("\n"+"#"*120)
print("STEP 31 — EXPORT TABLES 3–8 TO EXCEL")
print("#"*120)
# Table 3: Overall Cyberattack Detection Performance (Proposed AR-DNN + Multi-Agent AI)
bat_tr_scores,_=battery_agent.assess(X_train_scaled)
det_tr_scores=detection_agent.predict_proba(X_train_mi)
_,def_tr_scores=defense_agent.evaluate_defense(X_train_mi,det_tr_scores)
ma_tr_scores,ma_tr_preds,_,_,_=decision_agent.decide(bat_tr_scores,det_tr_scores,def_tr_scores)
ma_tr_row=compute_metrics_row("Multi-Agent AI (Train)",y_train,ma_tr_scores,ma_tr_preds)

table3=pd.DataFrame([
    {"Metric":"Accuracy (%)","Training":round(ma_tr_row["Accuracy"]*100,2),"Validation":round(ma_val_row["Accuracy"]*100,2),"Testing":round(ma_test_row["Accuracy"]*100,2)},
    {"Metric":"Precision (%)","Training":round(ma_tr_row["Precision"]*100,2),"Validation":round(ma_val_row["Precision"]*100,2),"Testing":round(ma_test_row["Precision"]*100,2)},
    {"Metric":"Recall (%)","Training":round(ma_tr_row["Recall"]*100,2),"Validation":round(ma_val_row["Recall"]*100,2),"Testing":round(ma_test_row["Recall"]*100,2)},
    {"Metric":"F1-score (%)","Training":round(ma_tr_row["F1"]*100,2),"Validation":round(ma_val_row["F1"]*100,2),"Testing":round(ma_test_row["F1"]*100,2)},
    {"Metric":"ROC-AUC","Training":round(ma_tr_row["ROC_AUC"],4),"Validation":round(ma_val_row["ROC_AUC"],4),"Testing":round(ma_test_row["ROC_AUC"],4)},
    {"Metric":"FPR (%)","Training":round(ma_tr_row["FPR"]*100,2),"Validation":round(ma_val_row["FPR"]*100,2),"Testing":round(ma_test_row["FPR"]*100,2)},
    {"Metric":"FNR (%)","Training":round(ma_tr_row["FNR"]*100,2),"Validation":round(ma_val_row["FNR"]*100,2),"Testing":round(ma_test_row["FNR"]*100,2)},
])

# Table 4: Adversarial Robustness Evaluation (Proposed Adversarially Robust AR-DNN)
table4=pd.DataFrame([
    {"Metric":"Accuracy (%)","Clean":round(rob_clean_r["Accuracy"]*100,2),"FGSM":round(rob_fgsm_r["Accuracy"]*100,2),"PGD":round(rob_pgd_r["Accuracy"]*100,2)},
    {"Metric":"Precision (%)","Clean":round(rob_clean_r["Precision"]*100,2),"FGSM":round(rob_fgsm_r["Precision"]*100,2),"PGD":round(rob_pgd_r["Precision"]*100,2)},
    {"Metric":"Recall (%)","Clean":round(rob_clean_r["Recall"]*100,2),"FGSM":round(rob_fgsm_r["Recall"]*100,2),"PGD":round(rob_pgd_r["Recall"]*100,2)},
    {"Metric":"F1-score (%)","Clean":round(rob_clean_r["F1"]*100,2),"FGSM":round(rob_fgsm_r["F1"]*100,2),"PGD":round(rob_pgd_r["F1"]*100,2)},
    {"Metric":"Accuracy Degradation (%)","Clean":0.0,"FGSM":round(rob_fgsm_r["Accuracy_Degradation"]*100,2),"PGD":round(rob_pgd_r["Accuracy_Degradation"]*100,2)},
    {"Metric":"Attack Success Rate (%)","Clean":0.0,"FGSM":round(rob_fgsm_r["Attack_Success_Rate"]*100,2),"PGD":round(rob_pgd_r["Attack_Success_Rate"]*100,2)},
    {"Metric":"Robustness Rate (%)","Clean":100.0,"FGSM":round(rob_fgsm_r["Robustness_Rate"]*100,2),"PGD":round(rob_pgd_r["Robustness_Rate"]*100,2)},
])

# Table 5: Multi-Agent AI Performance Evaluation
bat_agent_row=compute_metrics_row("Battery Monitoring Agent",y_test,bat_test_scores,(bat_test_scores>=0.5).astype(int))
det_agent_row=compute_metrics_row("Cyberattack Detection Agent",y_test,det_test_scores,(det_test_scores>=robust_threshold).astype(int))
def_agent_row=compute_metrics_row("Adversarial Defense Agent",y_test,def_test_scores,(def_test_scores>=robust_threshold).astype(int))
sec_agent_row=compute_metrics_row("Security Decision Agent",y_test,ma_test_scores,ma_test_preds)
table5=pd.DataFrame([
    {"Agent":r["Model"],"Accuracy (%)":round(r["Accuracy"]*100,2),"Precision (%)":round(r["Precision"]*100,2),"Recall (%)":round(r["Recall"]*100,2),"F1-score (%)":round(r["F1"]*100,2)}
    for r in [bat_agent_row,det_agent_row,def_agent_row,sec_agent_row]
])

# Measure 1, 2, 3, 4 agent coordination time & serialized communication overhead
agent_scaling_rows=[]
for num_ag in [1,2,3,4]:
    t0=time.perf_counter()
    for _ in range(20):
        if num_ag==1:
            _=det_test_scores>=decision_agent.threshold
            msg={"det":float(det_test_scores[0])}
        elif num_ag==2:
            _=(0.2*bat_test_scores+0.8*det_test_scores)>=decision_agent.threshold
            msg={"bat":float(bat_test_scores[0]),"det":float(det_test_scores[0])}
        elif num_ag==3:
            _=(0.15*bat_test_scores+0.60*det_test_scores+0.25*def_test_scores)>=decision_agent.threshold
            msg={"bat":float(bat_test_scores[0]),"det":float(det_test_scores[0]),"def":float(def_test_scores[0]),"rob":float(rob_test_scores[0])}
        else:
            _,_,_,_,_=decision_agent.decide(bat_test_scores,det_test_scores,def_test_scores)
            msg={"bat":float(bat_test_scores[0]),"det":float(det_test_scores[0]),"def":float(def_test_scores[0]),"rob":float(rob_test_scores[0]),"fused":float(ma_test_scores[0]),"decision":int(ma_test_preds[0]),"agreement":float(test_agreement)}
    dt_ms=((time.perf_counter()-t0)/20.0)*1000.0
    kb_per_decision=len(json.dumps(msg).encode("utf-8"))/1024.0
    agent_scaling_rows.append({"Num_Agents":num_ag,"Coordination_Time_ms":round(dt_ms,4),"Communication_Overhead_KB_per_decision":round(kb_per_decision,4)})
agent_scaling_df=pd.DataFrame(agent_scaling_rows)

table5b=pd.DataFrame([
    {"Metric":"Agent Coordination Time","Measured Value":round(float(agent_scaling_df.iloc[-1]["Coordination_Time_ms"]),4),"Unit":"ms (per batch)"},
    {"Metric":"Communication Overhead","Measured Value":round(float(agent_scaling_df.iloc[-1]["Communication_Overhead_KB_per_decision"]),4),"Unit":"KB/decision"},
    {"Metric":"Decision-Making Latency","Measured Value":round(t_ma_e2e*1000.0/len(y_test),4),"Unit":"ms/sample"},
])

# Table 6: Baseline Model Comparison
table6_models=["CNN","LSTM","BiLSTM","Transformer","DNN","Proposed AR-DNN with Multi-Agent AI"]
t6_map={r["Model"]:r for r in baseline_rows}
t6_map["Proposed AR-DNN with Multi-Agent AI"]=t6_map["Proposed AR-DNN + Multi-Agent AI"]
table6=pd.DataFrame([
    {"Model":m_name,"Accuracy (%)":round(t6_map[m_name]["Accuracy"]*100,2),"Precision (%)":round(t6_map[m_name]["Precision"]*100,2),"Recall (%)":round(t6_map[m_name]["Recall"]*100,2),"F1-score (%)":round(t6_map[m_name]["F1"]*100,2),"ROC-AUC":round(t6_map[m_name]["ROC_AUC"],4)}
    for m_name in table6_models
])

# Table 7: Ablation Study
ab_order=["Proposed complete","Without 1D-FCN","Without Transformer","Without FGSM/PGD training","Without Multi-Agent AI","Without MI"]
ab_map={r["Configuration"]:r for r in ablation_rows}
table7=pd.DataFrame([
    {"Configuration":"Proposed complete model" if c=="Proposed complete" else c,"Component Removed":ab_map[c]["Removed_Component"],"Accuracy (%)":round(ab_map[c]["Accuracy"]*100,2),"Precision (%)":round(ab_map[c]["Precision"]*100,2),"Recall (%)":round(ab_map[c]["Recall"]*100,2),"F1-score (%)":round(ab_map[c]["F1"]*100,2),"ROC-AUC":round(ab_map[c]["ROC_AUC"],4)}
    for c in ab_order
])

# Table 8: Computational Efficiency Comparison
t8_models=["CNN","LSTM","BiLSTM","Transformer","DNN","Proposed AR-DNN"]
t8_map={r["Model"]:r for r in comp_rows}
table8=pd.DataFrame([
    {"Model":m_name,"Training Time (s)":t8_map[m_name]["Training_Time_s"],"Inference Latency (ms/sample)":t8_map[m_name]["Inference_Latency_ms_per_sample"],"Memory (MB)":t8_map[m_name]["Memory_MB"],"Parameters":t8_map[m_name]["Parameters"],"Throughput (samples/s)":t8_map[m_name]["Throughput_samples_per_sec"]}
    for m_name in t8_models
])

excel_path="BMS_IDS_Results_Tables.xlsx"
with pd.ExcelWriter(excel_path,engine="openpyxl") as writer:
    table3.to_excel(writer,sheet_name="Table_3_Overall",index=False)
    table4.to_excel(writer,sheet_name="Table_4_Adv_Robustness",index=False)
    table5.to_excel(writer,sheet_name="Table_5_Multi_Agent",index=False)
    table5b.to_excel(writer,sheet_name="Table_5b_Coordination",index=False)
    table6.to_excel(writer,sheet_name="Table_6_Baselines",index=False)
    table7.to_excel(writer,sheet_name="Table_7_Ablation",index=False)
    table8.to_excel(writer,sheet_name="Table_8_Computational",index=False)
print("Saved Excel workbook:",excel_path)
print("\nTable 3:\n",table3.to_string(index=False))
print("\nTable 4:\n",table4.to_string(index=False))
print("\nTable 5:\n",table5.to_string(index=False))
print("\nTable 5b:\n",table5b.to_string(index=False))
print("\nTable 6:\n",table6.to_string(index=False))
print("\nTable 7:\n",table7.to_string(index=False))
print("\nTable 8:\n",table8.to_string(index=False))

########################################################################################################################
# STEP 32 — GENERATE ALL FIGURES (SEPARATE WINDOWS + 1000 DPI IN DEDICATED FOLDER)
########################################################################################################################
print("\n"+"#"*120)
print("STEP 32 — GENERATING FIGURES 1–10 AT 1000 DPI")
print("#"*120)
FIG_DIR=Path("BMS_IDS_Figures_1000DPI")
FIG_DIR.mkdir(parents=True,exist_ok=True)
plt.rcParams["font.family"]="Times New Roman"
plt.rcParams["font.weight"]="bold"
plt.rcParams["axes.labelweight"]="bold"
plt.rcParams["axes.titleweight"]="bold"
plt.rcParams["font.size"]=18
plt.rcParams["axes.titlesize"]=18
plt.rcParams["axes.labelsize"]=18
plt.rcParams["xtick.labelsize"]=16
plt.rcParams["ytick.labelsize"]=16
plt.rcParams["legend.fontsize"]=14

SHOW_PLOTS=(os.environ.get("HEADLESS_SAVE_ONLY")!="1")

def finalize_figure(fig,filename):
    for ax in fig.axes:
        ax.grid(False)
        for label in ax.get_xticklabels()+ax.get_yticklabels():
            label.set_fontfamily("Times New Roman")
            label.set_fontweight("bold")
    fig.tight_layout()
    out_path=FIG_DIR/filename
    fig.savefig(out_path,dpi=1000,bbox_inches="tight")
    print("Saved figure:",out_path)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig)

def add_bar_labels(ax,bars,fmt="{:.2f}",fontsize=13):
    for bar in bars:
        h=bar.get_height()
        ax.annotate(fmt.format(h),xy=(bar.get_x()+bar.get_width()/2.0,h),xytext=(0,4),textcoords="offset points",ha="center",va="bottom",fontsize=fontsize,fontfamily="Times New Roman",fontweight="bold")

fcn_df=pd.read_csv("FCN_Transformer_training_history.csv")
ardnn_df=pd.read_csv("AR_DNN_training_history.csv")

# Figure 1(a) — FCN+Transformer Accuracy
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
ax.plot(fcn_df["epoch"],fcn_df["train_accuracy"]*100.0,marker="o",linewidth=2.5,color="#1f77b4",label="Training Accuracy")
ax.plot(fcn_df["epoch"],fcn_df["val_accuracy"]*100.0,marker="s",linewidth=2.5,color="#d62728",label="Validation Accuracy")
ax.set_xlabel("Epoch",fontsize=18,fontweight="bold")
ax.set_ylabel("Accuracy (%)",fontsize=18,fontweight="bold")
ax.set_title("FCN + Transformer Training and Validation Accuracy",fontsize=18,fontweight="bold")
ax.legend(frameon=True)
finalize_figure(fig,"Figure_1a_FCN_Transformer_Accuracy.png")

# Figure 1(b) — FCN+Transformer Loss
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
ax.plot(fcn_df["epoch"],fcn_df["train_loss"],marker="o",linewidth=2.5,color="#2ca02c",label="Training Loss")
ax.plot(fcn_df["epoch"],fcn_df["val_loss"],marker="s",linewidth=2.5,color="#ff7f0e",label="Validation Loss")
ax.set_xlabel("Epoch",fontsize=18,fontweight="bold")
ax.set_ylabel("Binary Cross-Entropy Loss",fontsize=18,fontweight="bold")
ax.set_title("FCN + Transformer Training and Validation Loss",fontsize=18,fontweight="bold")
ax.legend(frameon=True)
finalize_figure(fig,"Figure_1b_FCN_Transformer_Loss.png")

# Figure 1(c) — AR-DNN Accuracy
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
ax.plot(ardnn_df["epoch"],ardnn_df["train_accuracy"]*100.0,marker="o",linewidth=2.5,color="#9467bd",label="Training Accuracy")
ax.plot(ardnn_df["epoch"],ardnn_df["val_accuracy"]*100.0,marker="s",linewidth=2.5,color="#8c564b",label="Validation Accuracy")
ax.set_xlabel("Epoch",fontsize=18,fontweight="bold")
ax.set_ylabel("Accuracy (%)",fontsize=18,fontweight="bold")
ax.set_title("AR-DNN Training and Validation Accuracy",fontsize=18,fontweight="bold")
ax.legend(frameon=True)
finalize_figure(fig,"Figure_1c_AR_DNN_Accuracy.png")

# Figure 1(d) — AR-DNN Loss
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
ax.plot(ardnn_df["epoch"],ardnn_df["train_loss"],marker="o",linewidth=2.5,color="#e377c2",label="Training Loss")
ax.plot(ardnn_df["epoch"],ardnn_df["val_loss"],marker="s",linewidth=2.5,color="#17becf",label="Validation Loss")
ax.set_xlabel("Epoch",fontsize=18,fontweight="bold")
ax.set_ylabel("Binary Cross-Entropy Loss",fontsize=18,fontweight="bold")
ax.set_title("AR-DNN Training and Validation Loss",fontsize=18,fontweight="bold")
ax.legend(frameon=True)
finalize_figure(fig,"Figure_1d_AR_DNN_Loss.png")

# Figure 2 — Confusion Matrix on Test Dataset
cm_test=confusion_matrix(y_test,ma_test_preds,labels=[0,1])
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
im=ax.imshow(cm_test,interpolation="nearest",cmap=plt.cm.YlGnBu)
fig.colorbar(im,ax=ax)
ax.set_xticks([0,1])
ax.set_yticks([0,1])
ax.set_xticklabels(["Normal","Attack"],fontsize=18,fontweight="bold")
ax.set_yticklabels(["Normal","Attack"],fontsize=18,fontweight="bold")
ax.set_xlabel("Predicted Class",fontsize=18,fontweight="bold")
ax.set_ylabel("Actual Class",fontsize=18,fontweight="bold")
ax.set_title("Confusion Matrix of Cyberattack Detection (Test)",fontsize=18,fontweight="bold")
thresh_cm=cm_test.max()/2.0
for i in range(2):
    for j in range(2):
        ax.text(j,i,f"{cm_test[i,j]}",ha="center",va="center",fontsize=18,fontweight="bold",color="white" if cm_test[i,j]>thresh_cm else "black")
finalize_figure(fig,"Figure_2_Confusion_Matrix.png")

# Figure 3 — ROC Curve Analysis
roc_colors={"CNN":"#e41a1c","LSTM":"#377eb8","BiLSTM":"#4daf4a","Transformer":"#984ea3","DNN":"#ff7f00","Proposed AR-DNN":"#a65628","Proposed AR-DNN + Multi-Agent AI":"#000000"}
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
for m_name in ["CNN","LSTM","BiLSTM","Transformer","DNN","Proposed AR-DNN + Multi-Agent AI"]:
    probs_m,_=model_curves[m_name]
    fpr_c,tpr_c,_=roc_curve(y_test,probs_m)
    auc_c=roc_auc_score(y_test,probs_m)
    ax.plot(fpr_c,tpr_c,linewidth=2.5,color=roc_colors[m_name],label=f"{m_name} (AUC={auc_c:.4f})")
ax.plot([0,1],[0,1],linestyle="--",linewidth=2.0,color="gray",label="Random Classifier")
ax.set_xlabel("False Positive Rate (FPR)",fontsize=18,fontweight="bold")
ax.set_ylabel("True Positive Rate (TPR / Recall)",fontsize=18,fontweight="bold")
ax.set_title("ROC Curve Analysis (Test Set)",fontsize=18,fontweight="bold")
ax.legend(loc="lower right",frameon=True,fontsize=12)
finalize_figure(fig,"Figure_3_ROC_Curve.png")

# Figure 4 — Precision-Recall Curve
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
for m_name in ["CNN","LSTM","BiLSTM","Transformer","DNN","Proposed AR-DNN + Multi-Agent AI"]:
    probs_m,_=model_curves[m_name]
    prec_c,rec_c,_=precision_recall_curve(y_test,probs_m)
    ap_c=average_precision_score(y_test,probs_m)
    ax.plot(rec_c,prec_c,linewidth=2.5,color=roc_colors[m_name],label=f"{m_name} (AP={ap_c:.4f})")
ax.set_xlabel("Recall",fontsize=18,fontweight="bold")
ax.set_ylabel("Precision",fontsize=18,fontweight="bold")
ax.set_title("Precision-Recall Curve Analysis (Test Set)",fontsize=18,fontweight="bold")
ax.legend(loc="lower left",frameon=True,fontsize=12)
finalize_figure(fig,"Figure_4_Precision_Recall_Curve.png")

# Figure 5 — Clean and Adversarial Accuracy Comparison
adv_df_plot=pd.DataFrame(adv_compare_rows).set_index("Model").loc[["CNN","LSTM","BiLSTM","Transformer","DNN","Proposed AR-DNN"]].reset_index()
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
x_pos=np.arange(3)
bar_w=0.13
m_colors=["#1b9e77","#d95f02","#7570b3","#e7298a","#66a61e","#e6ab02"]
for idx_m,row_m in adv_df_plot.iterrows():
    vals=[row_m["Clean_Acc"]*100.0,row_m["FGSM_Acc"]*100.0,row_m["PGD_Acc"]*100.0]
    bars=ax.bar(x_pos+(idx_m-2.5)*bar_w,vals,width=bar_w,color=m_colors[idx_m],label=row_m["Model"])
    add_bar_labels(ax,bars,fmt="{:.1f}",fontsize=10)
ax.set_xticks(x_pos)
ax.set_xticklabels(["Clean","FGSM","PGD"],fontsize=18,fontweight="bold")
ax.set_xlabel("Testing Conditions",fontsize=18,fontweight="bold")
ax.set_ylabel("Classification Accuracy (%)",fontsize=18,fontweight="bold")
ax.set_ylim(0,115)
ax.set_title("Clean and Adversarial Accuracy Comparison",fontsize=18,fontweight="bold")
ax.legend(frameon=True,fontsize=12,ncol=2)
finalize_figure(fig,"Figure_5_Clean_Adversarial_Accuracy.png")

# Figure 6 — FGSM and PGD Attack Success Rate Analysis
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
x_pos2=np.arange(2)
bar_w2=0.13
asr_colors=["#386cb0","#f0027f","#bf5b17","#666666","#7fc97f","#beaed4"]
for idx_m,row_m in adv_df_plot.iterrows():
    vals=[row_m["FGSM_ASR"]*100.0,row_m["PGD_ASR"]*100.0]
    bars=ax.bar(x_pos2+(idx_m-2.5)*bar_w2,vals,width=bar_w2,color=asr_colors[idx_m],label=row_m["Model"])
    add_bar_labels(ax,bars,fmt="{:.2f}",fontsize=10)
ax.set_xticks(x_pos2)
ax.set_xticklabels(["FGSM","PGD"],fontsize=18,fontweight="bold")
ax.set_xlabel("Adversarial Attack Methods",fontsize=18,fontweight="bold")
ax.set_ylabel("Attack Success Rate (%)",fontsize=18,fontweight="bold")
ax.set_ylim(0,max(adv_df_plot[["FGSM_ASR","PGD_ASR"]].max().max()*135.0,15.0))
ax.set_title("FGSM and PGD Attack Success Rate Analysis",fontsize=18,fontweight="bold")
ax.legend(frameon=True,fontsize=12,ncol=2)
finalize_figure(fig,"Figure_6_Attack_Success_Rate.png")

# Figure 7 — Multi-Agent AI Coordination Architecture Diagram
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
ax.set_xlim(0,10)
ax.set_ylim(0,10)
ax.axis("off")
def draw_box(x,y,w,h,text,fc):
    box=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2",facecolor=fc,edgecolor="#222222",linewidth=2.2)
    ax.add_patch(box)
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=14,fontfamily="Times New Roman",fontweight="bold",color="#111111")
draw_box(3.0,8.5,4.0,0.9,"BMS CAN Data Input\n(1D-FCN + Transformer + MI)", "#d0e1f9")
draw_box(0.5,5.5,3.8,1.3,"Battery Monitoring Agent\n(CAN ID, DLC, Payload, Temp/Volt)", "#fdebd0")
draw_box(5.7,5.5,3.8,1.3,"Cyberattack Detection Agent\n(Adversarially Robust AR-DNN)", "#d5f5e3")
draw_box(5.7,3.1,3.8,1.3,"Adversarial Defense Agent\n(FGSM/PGD Robustness Check)", "#fadbd8")
draw_box(2.7,1.4,4.6,1.1,"Security Decision Agent\n(Weighted Decision Fusion)", "#e8daef")
draw_box(2.9,0.1,4.2,0.85,"Final Decision & Alert Output\n(Normal / Cyberattack)", "#fcf3cf")
arrow_kw=dict(arrowstyle="-|>",lw=2.2,color="#222222",mutation_scale=18)
ax.annotate("",xy=(2.4,6.9),xytext=(4.3,8.45),arrowprops=arrow_kw)
ax.annotate("",xy=(7.6,6.9),xytext=(5.7,8.45),arrowprops=arrow_kw)
ax.annotate("",xy=(7.6,4.5),xytext=(7.6,5.45),arrowprops=arrow_kw)
ax.annotate("",xy=(5.7,6.15),xytext=(4.35,6.15),arrowprops=dict(arrowstyle="<->",lw=2.0,color="#555555",mutation_scale=16))
ax.annotate("",xy=(4.2,2.6),xytext=(2.4,5.45),arrowprops=arrow_kw)
ax.annotate("",xy=(5.8,2.6),xytext=(7.4,3.05),arrowprops=arrow_kw)
ax.annotate("",xy=(5.0,1.0),xytext=(5.0,1.35),arrowprops=arrow_kw)
ax.set_title("Multi-Agent AI Coordination Architecture",fontsize=18,fontweight="bold")
finalize_figure(fig,"Figure_7_Multi_Agent_Architecture.png")

# Figure 8(a) — Coordination Time vs Number of Agents
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
bars=ax.bar(agent_scaling_df["Num_Agents"].astype(str),agent_scaling_df["Coordination_Time_ms"],color=["#4e79a7","#f28e2b","#e15759","#76b7b2"],width=0.55)
add_bar_labels(ax,bars,fmt="{:.4f}",fontsize=14)
ax.set_xlabel("Number of Agents",fontsize=18,fontweight="bold")
ax.set_ylabel("Coordination Time (ms)",fontsize=18,fontweight="bold")
ax.set_ylim(0,agent_scaling_df["Coordination_Time_ms"].max()*1.25)
ax.set_title("Multi-Agent Coordination Time",fontsize=18,fontweight="bold")
finalize_figure(fig,"Figure_8a_Coordination_Time.png")

# Figure 8(b) — Communication Overhead vs Number of Agents
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
bars=ax.bar(agent_scaling_df["Num_Agents"].astype(str),agent_scaling_df["Communication_Overhead_KB_per_decision"],color=["#59a14f","#edc948","#b07aa1","#ff9da7"],width=0.55)
add_bar_labels(ax,bars,fmt="{:.4f}",fontsize=14)
ax.set_xlabel("Number of Agents",fontsize=18,fontweight="bold")
ax.set_ylabel("Communication Overhead (KB per decision)",fontsize=18,fontweight="bold")
ax.set_ylim(0,agent_scaling_df["Communication_Overhead_KB_per_decision"].max()*1.25)
ax.set_title("Multi-Agent Communication Overhead",fontsize=18,fontweight="bold")
finalize_figure(fig,"Figure_8b_Communication_Overhead.png")

# Figure 9 — Comparative Performance of Baseline Models
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
x_b=np.arange(len(table6))
bw=0.18
metrics_9=["Accuracy (%)","Precision (%)","Recall (%)","F1-score (%)"]
c_9=["#264653","#2a9d8f","#e9c46a","#e76f51"]
for i_m,m_col in enumerate(metrics_9):
    bars=ax.bar(x_b+(i_m-1.5)*bw,table6[m_col],width=bw,color=c_9[i_m],label=m_col.replace(" (%)",""))
    add_bar_labels(ax,bars,fmt="{:.1f}",fontsize=9)
ax.set_xticks(x_b)
ax.set_xticklabels(["CNN","LSTM","BiLSTM","Trans.","DNN","Proposed\nAR-DNN+MA"],fontsize=14,fontweight="bold")
ax.set_xlabel("Classification Models",fontsize=18,fontweight="bold")
ax.set_ylabel("Performance (%)",fontsize=18,fontweight="bold")
ax.set_ylim(0,115)
ax.set_title("Comparative Performance of Baseline Models",fontsize=18,fontweight="bold")
ax.legend(frameon=True,fontsize=13,ncol=2)
finalize_figure(fig,"Figure_9a_Baseline_Comparison.png")

fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
bars=ax.bar(["CNN","LSTM","BiLSTM","Trans.","DNN","Proposed\nAR-DNN+MA"],table6["ROC-AUC"]*100.0,color=["#8dd3c7","#ffffb3","#bebada","#fb8072","#80b1d3","#fdb462"],width=0.55)
add_bar_labels(ax,bars,fmt="{:.2f}",fontsize=13)
ax.set_xlabel("Classification Models",fontsize=18,fontweight="bold")
ax.set_ylabel("ROC-AUC (%)",fontsize=18,fontweight="bold")
ax.set_ylim(0,112)
ax.set_title("Baseline Models ROC-AUC Comparison",fontsize=18,fontweight="bold")
finalize_figure(fig,"Figure_9b_Baseline_ROC_AUC.png")

# Figure 10(a) — Inference Latency
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
bars=ax.bar(table8["Model"],table8["Inference Latency (ms/sample)"],color=["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#17becf"],width=0.55)
add_bar_labels(ax,bars,fmt="{:.4f}",fontsize=12)
ax.set_xlabel("Classification Models",fontsize=18,fontweight="bold")
ax.set_ylabel("Inference Latency (ms/sample)",fontsize=18,fontweight="bold")
ax.set_xticks(range(len(table8)))
ax.set_xticklabels(table8["Model"],rotation=15,fontsize=14,fontweight="bold")
ax.set_ylim(0,table8["Inference Latency (ms/sample)"].max()*1.25)
ax.set_title("Inference Latency Analysis",fontsize=18,fontweight="bold")
finalize_figure(fig,"Figure_10a_Inference_Latency.png")

# Figure 10(b) — Throughput
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
bars=ax.bar(table8["Model"],table8["Throughput (samples/s)"],color=["#66c2a5","#fc8d62","#8da0cb","#e78ac3","#a6d854","#ffd92f"],width=0.55)
add_bar_labels(ax,bars,fmt="{:.0f}",fontsize=12)
ax.set_xlabel("Classification Models",fontsize=18,fontweight="bold")
ax.set_ylabel("Throughput (samples/second)",fontsize=18,fontweight="bold")
ax.set_xticks(range(len(table8)))
ax.set_xticklabels(table8["Model"],rotation=15,fontsize=14,fontweight="bold")
ax.set_ylim(0,table8["Throughput (samples/s)"].max()*1.25)
ax.set_title("Throughput Analysis",fontsize=18,fontweight="bold")
finalize_figure(fig,"Figure_10b_Throughput.png")

# Figure 10(c) — Memory Consumption
fig=plt.figure(figsize=(10,8))
ax=fig.add_subplot(111)
bars=ax.bar(table8["Model"],table8["Memory (MB)"],color=["#e41a1c","#377eb8","#4daf4a","#984ea3","#ff7f00","#a65628"],width=0.55)
add_bar_labels(ax,bars,fmt="{:.2f}",fontsize=12)
ax.set_xlabel("Classification Models",fontsize=18,fontweight="bold")
ax.set_ylabel("Memory Usage (MB)",fontsize=18,fontweight="bold")
ax.set_xticks(range(len(table8)))
ax.set_xticklabels(table8["Model"],rotation=15,fontsize=14,fontweight="bold")
ax.set_ylim(0,table8["Memory (MB)"].max()*1.25)
ax.set_title("Memory Consumption Analysis",fontsize=18,fontweight="bold")
finalize_figure(fig,"Figure_10c_Memory_Consumption.png")

########################################################################################################################
# STEP 33 — SAVED FILES
########################################################################################################################
print("\n"+"#"*120)
print("SAVED FILES")
print("#"*120)
saved_files=[
"bms_scaler.pkl",
"bms_mi_scaler.pkl",
"BMS_FCN_Transformer_best.pth",
"BMS_FCN_Transformer_final.pth",
"FCN_Transformer_training_history.csv",
"X_train_MI_features.npy",
"X_val_MI_features.npy",
"X_test_MI_features.npy",
"X_train_SMOTE_features.npy",
"y_train_SMOTE.npy",
"selected_feature_indices.npy",
"mutual_information_feature_ranking.csv",
"bms_smote.pkl",
"AR_DNN_training_history.csv",
"AR_DNN_best_model.pth",
"AR_DNN_final_model.pth",
"AR_DNN_final_performance.csv",
"AR_DNN_robust_training_history.csv",
"AR_DNN_robust_model.pth",
"AR_DNN_robust_final_model.pth",
"AR_DNN_robust_performance.csv",
"AR_DNN_adversarial_robustness.csv",
"battery_monitoring_agent.pkl",
"security_decision_agent.pkl",
"attack_type_analysis.csv",
"target_signal_analysis.csv",
"baseline_comparison_results.csv",
"ablation_study_results.csv",
"computational_evaluation.csv",
"BMS_IDS_Results_Tables.xlsx",
"BMS_IDS_Figures_1000DPI/",
"train_window_metadata.csv",
"validation_window_metadata.csv",
"test_window_metadata.csv"
]
for file_name in saved_files:
    print(file_name)
########################################################################################################################
# STEP 34 — FINAL CLASS MAPPING
########################################################################################################################
print("\n"+"#"*120)
print("CLASS MAPPING")
print("#"*120)
print("0 = Normal")
print("1 = Cyberattack")
print("\nSMOTE CLASS BALANCING:")
print("Original Normal:",before_normal)
print("Original Attack:",before_attack)
print("SMOTE Normal:",after_normal)
print("SMOTE Attack:",after_attack)
print("SMOTE Balanced:",after_normal==after_attack)
########################################################################################################################
# COMPLETE
########################################################################################################################
print("\n"+"#"*120)
print("COMPLETE BMS IDS PIPELINE FINISHED")
print("#"*120)