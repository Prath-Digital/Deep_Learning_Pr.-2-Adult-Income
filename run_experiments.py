import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, optimizers, losses, initializers

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Ensure plots folder exists
os.makedirs('plots', exist_ok=True)

# Set consistent matplotlib / seaborn style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['figure.titlesize'] = 14
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11

print("--- Step 1: Data Loading & Preprocessing ---")
# 1.1 Load and inspect dataset
df = pd.read_csv('adult.csv')
print(f"Raw shape: {df.shape}")

# Strip whitespace from object/string columns
for col in df.select_dtypes(include=['object', 'string']):
    df[col] = df[col].str.strip()

# 1.2 Handle missing values
df.replace('?', np.nan, inplace=True)
null_counts = df.isnull().sum()
print("Missing values per column:\n", null_counts[null_counts > 0])
df.dropna(inplace=True)
print(f"Shape after dropna: {df.shape}")

# 1.3 Drop redundant columns
df.drop(columns=['fnlwgt', 'education'], inplace=True)
print(f"Shape after dropping redundant columns: {df.shape}")

# 1.4 Encode target
df['income'] = (df['income'] == '>50K').astype(int)
print("Target counts:\n", df['income'].value_counts())
print("Target ratio:\n", df['income'].value_counts(normalize=True))

# Class balance plot
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(x='income', data=df, palette=['#1f77b4', '#d62728'], ax=ax)
ax.set_title("Income Class Balance (0: <=50K, 1: >50K)", fontweight='bold')
ax.set_xlabel("Annual Income Category")
ax.set_ylabel("Count")
ax.set_xticklabels(['<=50K (Class 0)', '>50K (Class 1)'])
total = len(df)
for p in ax.patches:
    h = p.get_height()
    pct = 100 * h / total
    ax.annotate(f"{int(h):,} ({pct:.1f}%)", (p.get_x() + p.get_width() / 2., h / 2),
                ha='center', va='center', color='white', fontweight='bold', fontsize=11)
plt.tight_layout()
plt.savefig('plots/eda_class_balance.png', dpi=300)
plt.close()

# 1.5 Exploratory Visualizations
# (a) Age histogram by income
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(data=df, x='age', hue='income', multiple='stack', palette=['#3b528b', '#5ec962'], bins=30, ax=ax)
ax.set_title("Age Distribution by Income Level", fontweight='bold')
ax.set_xlabel("Age (years)")
ax.set_ylabel("Frequency")
plt.tight_layout()
plt.savefig('plots/eda_age_distribution.png', dpi=300)
plt.close()

# (b) Hours per week boxplot
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(x='income', y='hours.per.week', data=df, palette=['#440154', '#fde725'], ax=ax)
ax.set_title("Working Hours Per Week by Income", fontweight='bold')
ax.set_xticklabels(['<=50K', '>50K'])
ax.set_xlabel("Income Class")
ax.set_ylabel("Hours Per Week")
plt.tight_layout()
plt.savefig('plots/eda_hours_per_week.png', dpi=300)
plt.close()

# (c) Education.num countplot
fig, ax = plt.subplots(figsize=(10, 4))
sns.countplot(x='education.num', hue='income', data=df, palette=['#2b83ba', '#d7191c'], ax=ax)
ax.set_title("Education Level (education.num) by Income", fontweight='bold')
ax.set_xlabel("Education Level Numeric (1-16)")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig('plots/eda_education_num.png', dpi=300)
plt.close()

# (d) Correlation heatmap
numeric_cols = ['age', 'education.num', 'capital.gain', 'capital.loss', 'hours.per.week']
fig, ax = plt.subplots(figsize=(7, 5))
corr = df[numeric_cols + ['income']].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax, cbar=True)
ax.set_title("Correlation Heatmap of Numeric Features & Target", fontweight='bold')
plt.tight_layout()
plt.savefig('plots/eda_correlation_heatmap.png', dpi=300)
plt.close()

# 1.6 Encode categoricals & scale numerics
X = df.drop('income', axis=1)
y = df['income']

categorical_cols = X.select_dtypes(include=['object', 'category', 'string']).columns.tolist()
X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=float)
print(f"Encoded feature shape: {X_encoded.shape}")

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

X_train = X_train.values.astype(np.float32)
X_test = X_test.values.astype(np.float32)
y_train = y_train.values.astype(np.float32)
y_test = y_test.values.astype(np.float32)

print(f"X_train: {X_train.shape}, y_train: {y_train.shape}")
print(f"X_test: {X_test.shape}, y_test: {y_test.shape}")

# Separate a fixed 10% validation set from X_train for exact and consistent evaluation
val_size = int(len(X_train) * 0.1)
X_tr, X_val = X_train[:-val_size], X_train[-val_size:]
y_tr, y_val = y_train[:-val_size], y_train[-val_size:]

print("--- Step 2: Define build_ann() & Baseline ANN ---")
def build_ann(input_dim, hidden_units=[128, 64], activation='relu',
              initializer='glorot_uniform', use_batch_norm=False,
              optimizer='adam', loss='binary_crossentropy'):
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    
    for units in hidden_units:
        if use_batch_norm:
            model.add(layers.Dense(units, kernel_initializer=initializer, use_bias=False))
            model.add(layers.BatchNormalization())
            model.add(layers.Activation(activation))
        else:
            model.add(layers.Dense(units, activation=activation, kernel_initializer=initializer))
            
    model.add(layers.Dense(1, activation='sigmoid', kernel_initializer=initializer))
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
    return model

# Baseline ANN
model_base = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                       activation='relu', initializer='glorot_uniform',
                       use_batch_norm=False, optimizer='adam', loss='binary_crossentropy')
print("Baseline Summary:")
model_base.summary()

# Train baseline
print("Training Baseline ANN (50 epochs)...")
history_base = model_base.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                              epochs=50, batch_size=64, verbose=0)

# Plot Baseline Training Curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history_base.history['loss'], label='Train Loss', color='#CC0000', lw=2)
axes[0].plot(history_base.history['val_loss'], label='Val Loss', color='#2C2C2C', lw=2, linestyle='--')
axes[0].set_title("Loss Curve", fontweight='bold')
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history_base.history['accuracy'], label='Train Accuracy', color='#CC0000', lw=2)
axes[1].plot(history_base.history['val_accuracy'], label='Val Accuracy', color='#2C2C2C', lw=2, linestyle='--')
axes[1].set_title("Accuracy Curve", fontweight='bold')
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

fig.suptitle("Baseline ANN — Training Curves (ReLU · Glorot Uniform · Adam · BCE)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/baseline_training_curves.png', dpi=300)
plt.close()

# Baseline Evaluation
y_pred_prob_base = model_base.predict(X_test, verbose=0).flatten()
y_pred_base = (y_pred_prob_base > 0.5).astype(int)
print("Baseline Classification Report:")
print(classification_report(y_test, y_pred_base, digits=4))

# Confusion Matrix Heatmap
cm_base = confusion_matrix(y_test, y_pred_base)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm_base, annot=True, fmt='d', cmap='Blues',
            xticklabels=['<=50K', '>50K'], yticklabels=['<=50K', '>50K'], ax=ax)
ax.set_title("Baseline Confusion Matrix Heatmap", fontweight='bold')
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.tight_layout()
plt.savefig('plots/baseline_confusion_matrix.png', dpi=300)
plt.close()

# Metrics tracking list
results_data = []

def record_metrics(name, activation, init, loss_name, bn, opt, model, y_prob):
    y_pred = (y_prob > 0.5).astype(int)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average=None, labels=[0, 1])
    roc = roc_auc_score(y_test, y_prob)
    results_data.append({
        'Model': name,
        'Activation': activation,
        'Init': init,
        'Loss': loss_name,
        'BatchNorm': bn,
        'Optimizer': opt,
        'Test Acc': acc,
        'Prec(1)': prec[1],
        'Recall(1)': rec[1],
        'F1(1)': f1[1],
        'ROC-AUC': roc
    })
    print(f"Recorded: {name} -> Acc: {acc:.4f}, Prec(1): {prec[1]:.4f}, Rec(1): {rec[1]:.4f}, F1(1): {f1[1]:.4f}, ROC: {roc:.4f}", flush=True)

record_metrics("Baseline (Task 2)", "ReLU", "Glorot Uniform", "BCE", "No", "Adam", model_base, y_pred_prob_base)

print("--- Step 3: Activation Functions Comparison ---")
activations = ['relu', 'tanh', 'sigmoid', 'elu']
histories_act = {}
models_act = {}

for act in activations:
    print(f"Training activation: {act} (50 epochs)...")
    m = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                  activation=act, initializer='glorot_uniform',
                  use_batch_norm=False, optimizer='adam', loss='binary_crossentropy')
    h = m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64, verbose=0)
    models_act[act] = m
    histories_act[act] = h

# 2x2 comparison plot
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes_flat = axes.flatten()

for idx, act in enumerate(activations):
    ax = axes_flat[idx]
    h = histories_act[act]
    m = models_act[act]
    val_probs = m.predict(X_test, verbose=0).flatten()
    val_preds = (val_probs > 0.5).astype(int)
    f1_c1 = f1_score(y_test, val_preds, pos_label=1)
    final_val_acc = h.history['val_accuracy'][-1]
    
    ax.plot(h.history['accuracy'], label='Train Accuracy', color='#CC0000', lw=2)
    ax.plot(h.history['val_accuracy'], label='Val Accuracy', color='#2C2C2C', lw=2, linestyle='--')
    ax.axhline(0.75, color='gray', linestyle=':', label='75% Majority Baseline')
    ax.set_title(f"{act.upper()} | Val Acc: {final_val_acc*100:.2f}% | Val F1(1): {f1_c1:.4f}", fontweight='bold')
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.70, 0.90)
    ax.legend(loc='lower right')

plt.suptitle("Activation Comparison — 50 Epochs Training Dynamics (Adult Income)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/activation_comparison.png', dpi=300)
plt.close()

# Record best activation
best_act = 'elu' if f1_score(y_test, (models_act['elu'].predict(X_test, verbose=0).flatten() > 0.5).astype(int)) > f1_score(y_test, (models_act['relu'].predict(X_test, verbose=0).flatten() > 0.5).astype(int)) else 'relu'
record_metrics("Best Activation (Task 3)", best_act.upper(), "Glorot Uniform", "BCE", "No", "Adam",
               models_act[best_act], models_act[best_act].predict(X_test, verbose=0).flatten())

# Dead Neuron Check - ReLU
model_relu = models_act['relu']
intermediate_relu = keras.Model(inputs=model_relu.inputs, outputs=model_relu.layers[0].output)
activations_500 = intermediate_relu.predict(X_test[:500], verbose=0)
dead_fraction = np.mean(activations_500 == 0)
mean_act_per_neuron = np.mean(activations_500, axis=0)
print(f"ReLU Dead Neuron Fraction across 500 test samples: {dead_fraction*100:.2f}%", flush=True)

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(mean_act_per_neuron, bins=25, color='#d62728', edgecolor='black', alpha=0.7)
ax.axvline(0, color='black', linestyle='--', label='Zero Activation Threshold')
ax.set_title(f"ReLU First-Layer Activation Distribution (Dead Fraction: {dead_fraction*100:.2f}%)", fontweight='bold')
ax.set_xlabel("Mean Activation Value per Neuron")
ax.set_ylabel("Neuron Count")
ax.legend()
plt.tight_layout()
plt.savefig('plots/relu_dead_neurons.png', dpi=300)
plt.close()

# Gradient Flow Check - Sigmoid Hidden Layers
model_sig = models_act['sigmoid']
x_batch = tf.convert_to_tensor(X_tr[:64], dtype=tf.float32)
y_batch = tf.reshape(tf.convert_to_tensor(y_tr[:64], dtype=tf.float32), (-1, 1))

with tf.GradientTape() as tape:
    preds = model_sig(x_batch, training=True)
    loss_val = tf.keras.losses.binary_crossentropy(y_batch, preds)
grads = tape.gradient(loss_val, model_sig.trainable_variables)

# Calculate mean |gradient| for kernel weights of each Dense layer
grad_magnitudes = []
layer_labels = ["Dense 1 (Layer 1)", "Dense 2 (Layer 2)", "Output Dense (Layer 3)"]
# model_sig trainable_weights: [W1, b1, W2, b2, W3, b3]
for idx in [0, 2, 4]:
    g = grads[idx]
    mean_abs_grad = float(tf.reduce_mean(tf.abs(g)))
    grad_magnitudes.append(mean_abs_grad)

fig, ax = plt.subplots(figsize=(7, 4))
y_pos = np.arange(len(layer_labels))
bars = ax.barh(y_pos, grad_magnitudes, color=['#e41a1c', '#377eb8', '#4daf4a'], edgecolor='black')
ax.set_yticks(y_pos)
ax.set_yticklabels(layer_labels)
ax.invert_yaxis()
ax.set_xlabel("Mean Absolute Gradient Magnitude")
ax.set_title("Gradient Magnitude by Layer — Sigmoid Hidden Activations", fontweight='bold')
for bar in bars:
    w = bar.get_width()
    ax.annotate(f"{w:.2e}", (w, bar.get_y() + bar.get_height() / 2),
                xytext=(5, 0), textcoords='offset points', va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/sigmoid_gradient_flow.png', dpi=300)
plt.close()

print("--- Step 4: Weight Initialization Techniques ---")
initializers_list = ['glorot_uniform', 'glorot_normal', 'he_uniform', 'he_normal', 'zeros']
histories_init = {}
models_init = {}

# Save pre-training weights for he_normal and glorot_uniform
m_hen_pre = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                      activation='relu', initializer='he_normal')
w_hen_pre = m_hen_pre.layers[0].get_weights()[0].flatten()

m_gu_pre = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                     activation='relu', initializer='glorot_uniform')
w_gu_pre = m_gu_pre.layers[0].get_weights()[0].flatten()

for init_name in initializers_list:
    print(f"Training initialiser: {init_name} (50 epochs)...")
    m = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                  activation='relu', initializer=init_name,
                  use_batch_norm=False, optimizer='adam', loss='binary_crossentropy')
    h = m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64, verbose=0)
    models_init[init_name] = m
    histories_init[init_name] = h

# Convergence Speed Comparison Plot
fig, ax = plt.subplots(figsize=(10, 6))
styles = {
    'glorot_uniform': ('#1f77b4', '-'),
    'glorot_normal': ('#2ca02c', '--'),
    'he_uniform': ('#ff7f0e', '-.'),
    'he_normal': ('#d62728', '-'),
    'zeros': ('#7f7f7f', ':')
}

first_82_epochs = {}

for init_name in initializers_list:
    val_acc = histories_init[init_name].history['val_accuracy']
    color, ls = styles[init_name]
    ax.plot(val_acc, label=init_name, color=color, linestyle=ls, lw=2)
    # Check first epoch >= 82%
    crossed = [ep for ep, acc in enumerate(val_acc) if acc >= 0.82]
    if crossed:
        first_82_epochs[init_name] = crossed[0]
        ax.axvline(crossed[0], color=color, linestyle=':', alpha=0.6)
        ax.plot(crossed[0], val_acc[crossed[0]], marker='o', color=color, markersize=6)
        ax.annotate(f"Ep {crossed[0]}", (crossed[0], 0.82), xytext=(crossed[0]+0.5, 0.815),
                    fontsize=8, fontweight='bold', color=color)

ax.axhline(0.84, color='black', linestyle='--', label='84% Target Benchmark', alpha=0.7)
ax.set_title("Weight Initialisation — Convergence Speed Comparison (Adult Income Dataset)", fontweight='bold')
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Accuracy")
ax.set_ylim(0.70, 0.87)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('plots/initialiser_convergence.png', dpi=300)
plt.close()

# Zeros Failure Plot
fig, ax1 = plt.subplots(figsize=(8, 4))
ax2 = ax1.twinx()
loss_zeros = histories_init['zeros'].history['loss']
val_acc_zeros = histories_init['zeros'].history['val_accuracy']
l1 = ax1.plot(loss_zeros, color='#CC0000', label='Training Loss', lw=2)
l2 = ax2.plot(val_acc_zeros, color='#2C2C2C', linestyle='--', label='Validation Accuracy', lw=2)
ax2.axhline(0.752, color='gray', linestyle=':', label='75.2% Majority Class Baseline')
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Binary Cross-Entropy Loss", color='#CC0000')
ax2.set_ylabel("Validation Accuracy", color='#2C2C2C')
ax2.set_ylim(0.70, 0.85)
lines = l1 + l2
labels = [l.get_label() for l in lines] + ['75.2% Majority Baseline']
ax1.legend(lines + [plt.Line2D([0], [0], color='gray', linestyle=':')], labels, loc='center right')
plt.title("Zeros Initialisation Failure — Symmetry Problem Demonstration", fontweight='bold')
plt.tight_layout()
plt.savefig('plots/zeros_failure.png', dpi=300)
plt.close()

# Weight distribution 2x2 histograms
w_hen_post = models_init['he_normal'].layers[0].get_weights()[0].flatten()
w_gu_post = models_init['glorot_uniform'].layers[0].get_weights()[0].flatten()

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].hist(w_hen_pre, bins=40, color='#1f77b4', edgecolor='black', alpha=0.7)
axes[0, 0].set_title(f"He Normal (Initial) | Std: {np.std(w_hen_pre):.4f}", fontweight='bold')
axes[0, 1].hist(w_hen_post, bins=40, color='#ff7f0e', edgecolor='black', alpha=0.7)
axes[0, 1].set_title(f"He Normal (Trained 50 Ep) | Std: {np.std(w_hen_post):.4f}", fontweight='bold')

axes[1, 0].hist(w_gu_pre, bins=40, color='#2ca02c', edgecolor='black', alpha=0.7)
axes[1, 0].set_title(f"Glorot Uniform (Initial) | Std: {np.std(w_gu_pre):.4f}", fontweight='bold')
axes[1, 1].hist(w_gu_post, bins=40, color='#d62728', edgecolor='black', alpha=0.7)
axes[1, 1].set_title(f"Glorot Uniform (Trained 50 Ep) | Std: {np.std(w_gu_post):.4f}", fontweight='bold')

for ax in axes.flat:
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Frequency")
    ax.set_xlim(-0.6, 0.6)

plt.suptitle("Weight Distributions — Initial vs Trained (Layer 1 Dense)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/weight_distributions.png', dpi=300)
plt.close()

record_metrics("Best Initialiser (Task 4)", "ReLU", "He Normal", "BCE", "No", "Adam",
               models_init['he_normal'], models_init['he_normal'].predict(X_test, verbose=0).flatten())

print("--- Step 5: Loss Functions ---")
# Custom callback to compute validation F1 per epoch
class ValF1Callback(keras.callbacks.Callback):
    def __init__(self, val_x, val_y):
        super().__init__()
        self.val_x = val_x
        self.val_y = np.asarray(val_y).flatten()
        self.val_f1s = []
    def on_epoch_end(self, epoch, logs=None):
        probs = self.model.predict(self.val_x, verbose=0).flatten()
        preds = (probs > 0.5).astype(int)
        score = f1_score(self.val_y, preds, pos_label=1, zero_division=0)
        self.val_f1s.append(score)

# 5.2 MSE Loss model
cb_f1_base = ValF1Callback(X_val, y_val)
cb_f1_mse = ValF1Callback(X_val, y_val)

print("Retraining Baseline with F1 callback...")
m_base_track = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                         activation='relu', initializer='glorot_uniform', loss='binary_crossentropy')
m_base_track.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64, verbose=0, callbacks=[cb_f1_base])

print("Training MSE Loss Model (50 epochs)...")
model_mse = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                      activation='relu', initializer='he_normal', loss='mean_squared_error')
model_mse.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64, verbose=0, callbacks=[cb_f1_mse])

# Plot F1 over epochs comparison
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(cb_f1_base.val_f1s, label='BCE Loss (Baseline)', color='#1f77b4', lw=2)
ax.plot(cb_f1_mse.val_f1s, label='MSE Loss', color='#d62728', lw=2, linestyle='--')
ax.set_title("Validation F1-Score (Class 1) over 50 Epochs — BCE vs MSE", fontweight='bold')
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation F1-Score (>50K)")
ax.legend()
plt.tight_layout()
plt.savefig('plots/loss_f1_comparison.png', dpi=300)
plt.close()

# 5.3 Weighted Binary Cross-Entropy
classes_uniq = np.unique(y_tr)
weights = compute_class_weight('balanced', classes=classes_uniq, y=y_tr)
class_weight_dict = {int(classes_uniq[0]): float(weights[0]), int(classes_uniq[1]): float(weights[1])}
print(f"Computed Class Weights: {class_weight_dict}")

print("Training Weighted BCE Model (50 epochs)...")
model_wbce = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                       activation='relu', initializer='he_normal', loss='binary_crossentropy')
model_wbce.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64,
               class_weight=class_weight_dict, verbose=0)

y_prob_wbce = model_wbce.predict(X_test, verbose=0).flatten()
record_metrics("Weighted BCE (Task 5)", "ReLU", "He Normal", "Weighted BCE", "No", "Adam",
               model_wbce, y_prob_wbce)

# Grouped bar chart comparing Baseline vs Weighted BCE
y_pred_wbce = (y_prob_wbce > 0.5).astype(int)
p_base, r_base, f_base, _ = precision_recall_fscore_support(y_test, y_pred_base, labels=[1])
p_wbce, r_wbce, f_wbce, _ = precision_recall_fscore_support(y_test, y_pred_wbce, labels=[1])

fig, ax = plt.subplots(figsize=(7, 4.5))
x_idx = np.arange(3)
width = 0.35
ax.bar(x_idx - width/2, [p_base[0], r_base[0], f_base[0]], width, label='Baseline (Unweighted BCE)', color='#1f77b4')
ax.bar(x_idx + width/2, [p_wbce[0], r_wbce[0], f_wbce[0]], width, label='Weighted BCE', color='#ff7f0e')
ax.set_xticks(x_idx)
ax.set_xticklabels(['Precision (Class 1)', 'Recall (Class 1)', 'F1-Score (Class 1)'], fontweight='bold')
ax.set_ylabel("Score")
ax.set_ylim(0, 1.0)
ax.set_title("Minority-Class (>50K) Metric Trade-off: Baseline vs Weighted BCE", fontweight='bold')
for p in ax.patches:
    h = p.get_height()
    ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('plots/loss_weighted_bce_bars.png', dpi=300)
plt.close()

# 5.4 Focal Loss custom implementation
def focal_loss(gamma=2.0, alpha=0.25):
    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, (-1, 1)), tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        bce = -y_true * tf.math.log(y_pred) - (1.0 - y_true) * tf.math.log(1.0 - y_pred)
        weight = alpha * y_true * ((1.0 - y_pred) ** gamma) + (1.0 - alpha) * (1.0 - y_true) * (y_pred ** gamma)
        return tf.reduce_mean(weight * bce)
    return loss

print("Training Focal Loss Model (50 epochs)...")
model_focal = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                        activation='relu', initializer='he_normal', loss=focal_loss(gamma=2.0, alpha=0.25))
model_focal.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64, verbose=0)
y_prob_focal = model_focal.predict(X_test, verbose=0).flatten()
record_metrics("Focal Loss (Task 5)", "ReLU", "He Normal", "Focal Loss", "No", "Adam",
               model_focal, y_prob_focal)

print("--- Step 6: Batch Normalization ---")
# 6.1 Build Canonical BatchNorm Model
model_bn = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, kernel_initializer='he_normal', use_bias=False),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dense(64, kernel_initializer='he_normal', use_bias=False),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dense(1, activation='sigmoid')
])
model_bn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
print("Batch Normalization Model Summary:")
model_bn.summary()

# 6.3 Train and compare with vs without BatchNorm
print("Training BatchNorm Model (50 epochs)...")
history_bn = model_bn.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64, verbose=0)
y_prob_bn = model_bn.predict(X_test, verbose=0).flatten()
record_metrics("BatchNorm Model (Task 6)", "ReLU", "He Normal", "BCE", "Yes", "Adam",
               model_bn, y_prob_bn)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history_base.history['val_loss'], label='Baseline (No BN)', color='#1f77b4', lw=2)
axes[0].plot(history_bn.history['val_loss'], label='With BatchNorm', color='#d62728', lw=2, linestyle='--')
axes[0].set_title("Validation Loss Comparison", fontweight='bold')
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(history_base.history['val_accuracy'], label='Baseline (No BN)', color='#1f77b4', lw=2)
axes[1].plot(history_bn.history['val_accuracy'], label='With BatchNorm', color='#d62728', lw=2, linestyle='--')
axes[1].set_title("Validation Accuracy Comparison", fontweight='bold')
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

plt.suptitle("Batch Normalization vs Baseline — Training Dynamics (Adult Income)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/batchnorm_dynamics.png', dpi=300)
plt.close()

# 6.4 BatchNorm Position Experiment (Before vs After Activation)
model_bn_before = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, kernel_initializer='he_normal', use_bias=False),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dense(64, kernel_initializer='he_normal', use_bias=False),
    layers.BatchNormalization(),
    layers.Activation('relu'),
    layers.Dense(1, activation='sigmoid')
])
model_bn_before.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

model_bn_after = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, kernel_initializer='he_normal', activation='relu'),
    layers.BatchNormalization(),
    layers.Dense(64, kernel_initializer='he_normal', activation='relu'),
    layers.BatchNormalization(),
    layers.Dense(1, activation='sigmoid')
])
model_bn_after.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("Training BatchNorm Position Models (30 epochs)...")
h_before = model_bn_before.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=30, batch_size=64, verbose=0)
h_after = model_bn_after.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=30, batch_size=64, verbose=0)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(h_before.history['val_accuracy'], label='BN Before Activation (Canonical)', color='#2ca02c', lw=2)
ax.plot(h_after.history['val_accuracy'], label='BN After Activation', color='#9467bd', lw=2, linestyle='--')
ax.set_title("BatchNorm Placement Experiment — Validation Accuracy (30 Epochs)", fontweight='bold')
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Accuracy")
ax.legend()
plt.tight_layout()
plt.savefig('plots/batchnorm_position.png', dpi=300)
plt.close()

# 6.5 Inspect Learned Gamma & Beta
bn_layer_1 = [l for l in model_bn.layers if isinstance(l, layers.BatchNormalization)][0]
gamma, beta, running_mean, running_var = bn_layer_1.get_weights()

fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
axes[0].bar(range(len(gamma)), gamma, color='#1f77b4', width=0.8)
axes[0].set_title(f"Learned Gamma (Scale) Parameters — First BN Layer (128 Neurons)", fontweight='bold')
axes[0].set_ylabel("Gamma Value")
axes[0].axhline(1.0, color='gray', linestyle=':', label='Initial Value (1.0)')
axes[0].legend(loc='upper right')

axes[1].bar(range(len(beta)), beta, color='#ff7f0e', width=0.8)
axes[1].set_title("Learned Beta (Shift) Parameters — First BN Layer (128 Neurons)", fontweight='bold')
axes[1].set_xlabel("Neuron Index")
axes[1].set_ylabel("Beta Value")
axes[1].axhline(0.0, color='gray', linestyle=':', label='Initial Value (0.0)')
axes[1].legend(loc='upper right')

plt.tight_layout()
plt.savefig('plots/batchnorm_gamma_beta.png', dpi=300)
plt.close()

print("--- Step 7: Optimizers & Final Evaluation ---")
# 7.1 Build 5 Optimizer Models
opt_configs = {
    'Vanilla SGD': 'sgd',
    'SGD + Momentum': optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'RMSprop': 'rmsprop',
    'Adam (Default)': 'adam',
    'Adam (Explicit)': optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)
}

histories_opt = {}
models_opt = {}

first_83_epochs = {}

for opt_name, opt_obj in opt_configs.items():
    print(f"Training optimizer: {opt_name} (50 epochs)...")
    m = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                  activation='relu', initializer='he_normal',
                  use_batch_norm=True, optimizer=opt_obj, loss='binary_crossentropy')
    h = m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=50, batch_size=64, verbose=0)
    models_opt[opt_name] = m
    histories_opt[opt_name] = h
    
    val_acc = h.history['val_accuracy']
    crossed = [ep for ep, acc in enumerate(val_acc) if acc >= 0.83]
    if crossed:
        first_83_epochs[opt_name] = crossed[0]

# 7.2 Optimizer Convergence Plot
fig, ax = plt.subplots(figsize=(10, 6))
opt_styles = {
    'Vanilla SGD': ('#7f7f7f', ':'),
    'SGD + Momentum': ('#ff7f0e', '-.'),
    'RMSprop': ('#2ca02c', '--'),
    'Adam (Default)': ('#1f77b4', '-'),
    'Adam (Explicit)': ('#d62728', '-')
}

for opt_name, (color, ls) in opt_styles.items():
    val_acc = histories_opt[opt_name].history['val_accuracy']
    ax.plot(val_acc, label=opt_name, color=color, linestyle=ls, lw=2)
    if opt_name in first_83_epochs:
        ep = first_83_epochs[opt_name]
        ax.annotate(f"Cross 83%: Ep {ep}", xy=(ep, 0.83), xytext=(ep, 0.81 - 0.008*list(opt_styles.keys()).index(opt_name)),
                    arrowprops=dict(facecolor=color, arrowstyle="->", lw=1.5),
                    fontsize=8, fontweight='bold', color=color)

ax.axhline(0.80, color='gray', linestyle=':', label='80% Reference Line')
ax.axhline(0.86, color='black', linestyle='--', label='86% Reference Line')
ax.set_title("Optimizer Comparison — Validation Accuracy over 50 Epochs (Adult Income ANN)", fontweight='bold')
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation Accuracy")
ax.set_ylim(0.75, 0.87)
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('plots/optimiser_convergence.png', dpi=300)
plt.close()

# 7.4 Learning Rate Sensitivity (SGD vs Adam)
sgd_lrs = [0.0001, 0.001, 0.01, 0.1]
adam_lrs = [0.0001, 0.001, 0.01]

hist_sgd_lr = {}
hist_adam_lr = {}

print("Training Learning Rate Sensitivity experiments (30 epochs each)...")
for lr in sgd_lrs:
    m = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                  activation='relu', initializer='he_normal', use_batch_norm=True,
                  optimizer=optimizers.SGD(learning_rate=lr), loss='binary_crossentropy')
    h = m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=30, batch_size=64, verbose=0)
    hist_sgd_lr[lr] = h

for lr in adam_lrs:
    m = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                  activation='relu', initializer='he_normal', use_batch_norm=True,
                  optimizer=optimizers.Adam(learning_rate=lr), loss='binary_crossentropy')
    h = m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=30, batch_size=64, verbose=0)
    hist_adam_lr[lr] = h

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for lr, h in hist_sgd_lr.items():
    axes[0].plot(h.history['val_loss'], label=f'SGD lr={lr}', lw=1.8)
axes[0].set_title("SGD Learning Rate Sensitivity", fontweight='bold')
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Validation Loss")
axes[0].set_ylim(0.3, 0.8)
axes[0].legend()

for lr, h in hist_adam_lr.items():
    axes[1].plot(h.history['val_loss'], label=f'Adam lr={lr}', lw=1.8)
axes[1].set_title("Adam Learning Rate Sensitivity", fontweight='bold')
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation Loss")
axes[1].set_ylim(0.3, 0.8)
axes[1].legend()

plt.suptitle("Learning Rate Sensitivity — SGD vs Adam (Validation Loss)", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/lr_sensitivity.png', dpi=300)
plt.close()

# 7.5 Final Combined ANN
print("Training Final Combined Model (80 epochs with Class Weighting)...")
model_final = build_ann(input_dim=X_train.shape[1], hidden_units=[128, 64],
                        activation='relu', initializer='he_normal',
                        use_batch_norm=True, optimizer='adam', loss='binary_crossentropy')
history_final = model_final.fit(X_tr, y_tr, validation_data=(X_val, y_val),
                                epochs=80, batch_size=64, class_weight=class_weight_dict, verbose=0)
y_prob_final = model_final.predict(X_test, verbose=0).flatten()
record_metrics("Final Combined (Task 7)", "ReLU", "He Normal", "Weighted BCE", "Yes", "Adam",
               model_final, y_prob_final)

# 7.6 Full Results Table & ROC Curves
results_df = pd.DataFrame(results_data)
print("\n=== FINAL RESULTS COMPARISON TABLE ===")
print(results_df.to_string(index=False))

# Render styled DataFrame to image
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.axis('off')
table_data = []
header = list(results_df.columns)
for idx, row in results_df.iterrows():
    table_data.append([
        row['Model'], row['Activation'], row['Init'], row['Loss'],
        row['BatchNorm'], row['Optimizer'],
        f"{row['Test Acc']:.4f}", f"{row['Prec(1)']:.4f}",
        f"{row['Recall(1)']:.4f}", f"{row['F1(1)']:.4f}", f"{row['ROC-AUC']:.4f}"
    ])

tbl = ax.table(cellText=table_data, colLabels=header, loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 1.8)

# Highlight max F1(1) and ROC-AUC
max_f1_idx = results_df['F1(1)'].idxmax()
max_roc_idx = results_df['ROC-AUC'].idxmax()

for c_idx in range(len(header)):
    cell = tbl[(0, c_idx)]
    cell.set_facecolor('#2b5c8f')
    cell.set_text_props(color='white', fontweight='bold')

for r_idx in range(len(results_df)):
    if r_idx == max_f1_idx:
        tbl[(r_idx+1, 9)].set_facecolor('#ffcccc')
        tbl[(r_idx+1, 9)].set_text_props(fontweight='bold')
    if r_idx == max_roc_idx:
        tbl[(r_idx+1, 10)].set_facecolor('#ffcccc')
        tbl[(r_idx+1, 10)].set_text_props(fontweight='bold')

plt.title("Performance Summary Across All Experimental Stages", fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('plots/results_table.png', dpi=300)
plt.close()

# ROC Curves: Baseline, Weighted BCE, and Final Combined
fpr_base, tpr_base, _ = roc_curve(y_test, y_pred_prob_base)
roc_auc_base = auc(fpr_base, tpr_base)

fpr_wbce, tpr_wbce, _ = roc_curve(y_test, y_prob_wbce)
roc_auc_wbce = auc(fpr_wbce, tpr_wbce)

fpr_final, tpr_final, _ = roc_curve(y_test, y_prob_final)
roc_auc_final = auc(fpr_final, tpr_final)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_base, tpr_base, color='#1f77b4', lw=2, label=f'Baseline ANN (AUC = {roc_auc_base:.4f})')
ax.plot(fpr_wbce, tpr_wbce, color='#ff7f0e', lw=2, linestyle='--', label=f'Weighted BCE (AUC = {roc_auc_wbce:.4f})')
ax.plot(fpr_final, tpr_final, color='#2ca02c', lw=2.5, label=f'Final Combined ANN (AUC = {roc_auc_final:.4f})')
ax.plot([0, 1], [0, 1], color='gray', linestyle=':', label='Random Chance (AUC = 0.5000)')
ax.set_title("Receiver Operating Characteristic (ROC) Comparison", fontweight='bold')
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc='lower right', fontsize=11)
plt.tight_layout()
plt.savefig('plots/roc_curves.png', dpi=300)
plt.close()

print("\n--- All Experiments Completed and Plots Successfully Generated! ---")
