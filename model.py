import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
data=pd.read_csv('Crop_Recommendation.csv')
data.head()
data.shape
data.isnull().sum()
x=data.iloc[:,:-1]
y=data.iloc[:,-1]
x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=42,test_size=0.2)
model=RandomForestClassifier()
model.fit(x_train,y_train)
pickle.dump(model,open('model.pkl',"wb"))