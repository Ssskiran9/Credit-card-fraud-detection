import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

#step 1

# load data

df = pd.read_csv(r"C:\Users\saiki\Desktop\projects2\creditcard.csv")


#step 2 

#time feature not useful
df = df.drop(['Time'], axis=1)

# Separate features x and y
X = df.drop(['Class'], axis=1)
y = df['Class']

# normalization
scaler = StandardScaler()
X['Amount'] = scaler.fit_transform(X['Amount'].values.reshape(-1, 1))


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



X_train_normal = X_train[y_train == 0] 
print(f"AE Training Samples (Normal): {X_train_normal.shape[0]}")
print(f"Test Samples (Mixed): {X_test.shape[0]}")



#Hyperparameters ---
INPUT_DIM = X_train_normal.shape[1] 
LATENT_DIM = 14 


input_layer = Input(shape=(INPUT_DIM,))

encoder = Dense(20, activation='relu')(input_layer) 

latent_layer = Dense(LATENT_DIM, activation='relu', name='latent_space')(encoder) 


decoder = Dense(20, activation='relu')(latent_layer)

output_layer = Dense(INPUT_DIM, activation='linear')(decoder) 

autoencoder = Model(inputs=input_layer, outputs=output_layer)

autoencoder.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

autoencoder.summary()






history = autoencoder.fit(
    X_train_normal, X_train_normal, 
    epochs=50,                      
    batch_size=256,                 
    shuffle=True,                   
    validation_split=0.1            
)

X_test_predictions = autoencoder.predict(X_test)

#anamoly 
mse = np.mean(np.power(X_test.values - X_test_predictions, 2), axis=1)

#dataframe for analysis
error_df = pd.DataFrame({'Reconstruction_Error': mse, 'True_Class': y_test})







precision, recall, thresholds = precision_recall_curve(error_df.True_Class, error_df.Reconstruction_Error)


i = np.where(precision >= 0.85)[0][-1] 


# Let's use the 95th percentile of the normal training error for a starting threshold:
normal_predictions = autoencoder.predict(X_train_normal)
normal_mse = np.mean(np.power(X_train_normal.values - normal_predictions, 2), axis=1)
threshold = np.quantile(normal_mse, 0.95) # 95th percentile of normal data error

print(f"\nCalculated Anomaly Threshold (95th Percentile of Normal Error): {threshold:.4f}")




y_pred = [1 if e > threshold else 0 for e in error_df.Reconstruction_Error.values]

print("\n--- Model Performance Report ---")
print(classification_report(error_df.True_Class, y_pred))

# Confusion Matrix for clear TPs, FPs, TNs, FNs
print("\n--- Confusion Matrix ---")
print(confusion_matrix(error_df.True_Class, y_pred))

