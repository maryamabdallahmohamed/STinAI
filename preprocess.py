import pandas as pd
from sklearn.preprocessing import StandardScaler
df=pd.read_csv('data/possum.csv')
df.drop(columns=['case'], inplace=True)
df=df[df['skullw']<60]
df=df[df['taill']<40]
df=df[df['taill']>32]
df=df[df['belly']>30]
df=df[df['belly']<36]
df['gender']=df['sex'].apply(lambda x: 1 if x=='f' else 0)
df['Pop_encoded']=df['Pop'].apply(lambda x: 1 if x=='A' else (2 if x=='B' else 3))
df.drop(columns=['sex','Pop'], inplace=True)
train_df=pd.DataFrame(df.iloc[:25, :])
test_df=pd.DataFrame(df.iloc[25:, :])
scaler=StandardScaler()
scaler.fit(train_df.drop(columns=['gender']))
train_df_scaled=scaler.transform(train_df.drop(columns=['gender']))
test_df_scaled=scaler.transform(test_df.drop(columns=['gender']))
train_df_scaled=pd.DataFrame(train_df_scaled, columns=train_df.drop(columns=['gender']).columns)
test_df_scaled=pd.DataFrame(test_df_scaled, columns=test_df.drop(columns=['gender']).columns)
train_df_scaled.to_csv('data/train_scaled.csv', index=False)
test_df_scaled.to_csv('data/test_scaled.csv', index=False)