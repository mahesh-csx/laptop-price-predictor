import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings 
warnings.filterwarnings('ignore') 

df = pd.read_csv('Laptop_price.csv')
print(df.head(6))


print(df.shape)
print(df.info())
print(df.describe())
print(df.isna().sum())
print(df.columns)

numeric_columns = ['Processor_Speed', 'RAM_Size', 'Storage_Capacity',
       'Screen_Size', 'Weight', 'Price']

# for col in numeric_columns:
#     plt.figure(figsize=(6,6))
#     sns.histplot(df[col],kde = True,bins = 10)
# plt.show()

sns.countplot(x = df['Brand'])
# plt.show()

for col in numeric_columns:
    plt.figure(figsize=(6,6))
    sns.boxplot(x = df[col])
# plt.show()

sns.heatmap(df.corr(numeric_only=True),annot = True)
# plt.show()

print(df.duplicated().sum())

print(df['Brand'].unique())

print(df['Brand'].value_counts())

df = pd.get_dummies(df,columns=['Brand'],drop_first=True)
df = df.astype(int)
print(df)

from sklearn.preprocessing import StandardScaler

columns =['Processor_Speed', 'RAM_Size', 'Storage_Capacity',
       'Screen_Size', 'Weight']
scaler = StandardScaler()

df[columns] = scaler.fit_transform(df[columns])
#feature scaling
print(df)

from scipy.stats import pearsonr

selected_features = ['Brand_Asus','Brand_Dell','Brand_HP','Brand_Lenovo', 'Processor_Speed', 'RAM_Size', 'Storage_Capacity',
       'Screen_Size', 'Weight', ]

correlation = {}

for col in selected_features:
    corr,p_value = pearsonr(df[col],df['Price'])
    correlation[col] = corr

print(correlation)

sorted_corr = dict(sorted(correlation.items()))
key = lambda x: abs(x[1],reverse = True)
print(sorted_corr)


from scipy.stats import chi2_contingency

cat_features = [
'Brand_Asus','Brand_Dell','Brand_HP','Brand_Lenovo'
]

# significance level
alpha = 0.05

# convert price to categorical (required for chi-square)
df['price_bin'] = pd.qcut(df['Price'], q=4, labels=False)

chi2_results = {}

for col in cat_features:
    contingency = pd.crosstab(df[col], df['price_bin'])
    chi2, p, _, _ = chi2_contingency(contingency)
    
    decision = "Keep" if p < alpha else "Drop"
    
    chi2_results[col] = {
        "chi2": chi2,
        "p_value": p,
        "decision": decision
    }

chi2_df = pd.DataFrame(chi2_results).T
chi2_df = chi2_df.sort_values(by="p_value")

print(chi2_df)

final_df = df[['Processor_Speed','RAM_Size','Storage_Capacity','Screen_Size','Weight','Brand_Asus','Brand_Dell','Brand_HP','Brand_Lenovo','Price']]

print(final_df)
print(df)

from sklearn.model_selection import train_test_split

X = final_df.drop('Price',axis = 1)
y = final_df['Price']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42)

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train,y_train)

y_pred = model.predict(X_test)

from sklearn.metrics import r2_score

r2 = r2_score(y_test,y_pred)
print(r2)

n = X_test.shape[0]
p = X_test.shape[1]

adjusted_r2 = 1-(1-r2)*(n-1)/(n-p-1)
print(adjusted_r2)

import joblib

joblib.dump(model,"linear.pkl")
joblib.dump(scaler,"scale.pkl")
joblib.dump(X.columns,'test_columns.pkl')


import streamlit as st

model = joblib.load("linear.pkl")
scaler = joblib.load("scale.pkl")
expect_columns = joblib.load("test_columns.pkl")

st.title("Laptop Price Predictor By Mahesh 💻")
st.markdown("Provide the following detail to check your laptop price")

Processor_Speed = st.slider("processor_speed(GHz)",1.5,3.9)
RAM_size = st.slider("ram_speed(GB)",4,32)
Storage_Capacity = st.slider("storage(GB)",128,2048)
Screen_Size = st.slider("Screen_Size(inch)",11,16)
Brand = st.selectbox("brand(company)",["Brand_Asus","Brand_Dell","Brand_HP","Brand_Lenovo"])

if st.button("Predict"):
    raw_input = {
        'Processor_Speed':Processor_Speed,
        'RAM_size':RAM_size,
        'Storage_Capacity':Storage_Capacity,
        'Screen_Size':Screen_Size,
        'Brand':1
    }


    input_df = pd.DataFrame([raw_input])
    for col in expect_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expect_columns] 

    scaled_input = scaler.transform(input_df)

    prediction = model.predict(input_df)[0]

    st.write(f"Price of your Laptop is: {prediction}")