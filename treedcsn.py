import numpy as np 
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn import metrics

path= 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%203/data/drug200.csv'
my_data = pd.read_csv(path)

#print(my_data.info())

#categorização
label= LabelEncoder()
my_data['Sex'] = label.fit_transform(my_data['Sex'])

bp_chol_map = {'LOW': 0, 'NORMAL': 1, 'HIGH': 2}
my_data['BP'] = label.fit_transform(my_data['BP'].map(bp_chol_map))
my_data['Cholesterol'] = label.fit_transform(my_data['Cholesterol'].map(bp_chol_map))

my_data.isnull().sum()

custom_map = {'drugA':0,'drugB':1,'drugC':2,'drugX':3,'drugY':4} #label
my_data['Drug_num'] = my_data['Drug'].map(custom_map) #nova coluna

#print(my_data.drop('Drug',axis=1).corr()['Drug_num'])

category_count = my_data['Drug'].value_counts()

plt.bar(category_count.index,category_count.values)
plt.show()

y = my_data['Drug']
X = my_data.drop(['Drug','Drug_num'],axis=1)

xtrain,xtest,ytrain,ytest = train_test_split(X,y,test_size=0.33,random_state=42)

drugTree = DecisionTreeClassifier(criterion='entropy',max_depth=4) #Arvore decisão com no maximo 4 ramos

drugTree.fit(xtrain,ytrain)

predict = drugTree.predict(xtest)

print(metrics.accuracy_score(ytest,predict))

plot_tree(drugTree, 
          feature_names=X.columns, 
          class_names=drugTree.classes_)
plt.show()



my_data['Sex'] = my_data['Sex'].map({'F': 0, 'M': 1})


bp_chol_map = {'LOW': 0, 'NORMAL': 1, 'HIGH': 2}
my_data['BP'] = my_data['BP'].map(bp_chol_map)
my_data['Cholesterol'] = my_data['Cholesterol'].map(bp_chol_map)


category_count = my_data['Drug'].value_counts()
plt.bar(category_count.index, category_count.values)
plt.title("Distribuição dos Medicamentos")
plt.show()


y = my_data['Drug']
X = my_data.drop(['Drug'], axis=1) # Apenas dropando o alvo


xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.33, random_state=42)


drugTree = DecisionTreeClassifier(criterion='entropy', max_depth=4) 
drugTree.fit(xtrain, ytrain)


predict = drugTree.predict(xtest)
print(f"Acurácia: {metrics.accuracy_score(ytest, predict):.4f}")

plt.figure(figsize=(16, 8)) 
plot_tree(drugTree, 
          feature_names=X.columns, 
          class_names=drugTree.classes_,
          filled=True,     
          rounded=True,    
          fontsize=10)    
plt.show()