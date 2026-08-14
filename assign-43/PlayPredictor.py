import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def CheckAccuracy(X,Y,K):

    X_train,X_test,Y_train,Y_test=train_test_split(
        X,
        Y,
        test_size=0.5,
        random_state=1
    )

    Classifier=KNeighborsClassifier(n_neighbors=K)

    Classifier.fit(X_train,Y_train)

    Y_Predicted=Classifier.predict(X_test)

    Accuracy=accuracy_score(Y_test,Y_Predicted)

    return Accuracy

# Main function

def PlayPredictor(Datapath):

    Border="_"*50

    # Step 1 : Load the Dataset

    print(Border)
    print("Step 1 : Load the Dataset")
    print(Border)

    df=pd.read_csv(Datapath)

    print("Dataset loaded successfully")
    print()
    print(df)

# Step 2 : Clean, Prepare and Manipulate Data

    print(Border)
    print("Step 2 : Clean, Prepare and Manipulate Data")
    print(Border)

    WeatherEncoder=LabelEncoder()
    TemperatureEncoder=LabelEncoder()
    PlayEncoder=LabelEncoder()

    df["Wether"]=WeatherEncoder.fit_transform(df["Wether"])
    df["Temperature"]=TemperatureEncoder.fit_transform(df["Temperature"])
    df["Play"]=PlayEncoder.fit_transform(df["Play"])

    print("Dataset after Label Encoding")
    print()
    print(df)

# Select Independent and Dependent Variables

    X=df[["Wether","Temperature"]]

    Y=df["Play"]

    print()
    print("Independent Variables are: Wether,Temperature")
    print("Dependent Variable is:Play")

# Step 3 : Train Data

    print(Border)
    print("Step 3 : Train Data")
    print(Border)

    Classifier = KNeighborsClassifier(n_neighbors=3)

    Classifier.fit(X,Y)

    print("KNN Classifier trained successfully")
    print("Value of K is:3")

 # Step 4 : Test Data

    print(Border)
    print("Step 4 : Test Data")
    print(Border)

    print("Enter Wether and Temperature information")

    Weather=input("Enter Weather (Sunny/Overcast/Rainy): ")
    Temperature=input("Enter Temperature (Hot/Cool/Mild): ")

# Convert string input into numerical values

    WeatherValue=WeatherEncoder.transform([Weather])[0]
    TemperatureValue=TemperatureEncoder.transform([Temperature])[0]

    TestData=[[WeatherValue,TemperatureValue]]

    Result=Classifier.predict(TestData)

    FinalResult=PlayEncoder.inverse_transform(Result)

    print()
    print("Prediction is:",FinalResult[0])

# Step 5 : Calculate Accuracy

    print(Border)
    print("Step 5 : Calculate Accuracy")
    print(Border)

    print("Accuracy by changing value of K")
    print()

    for K in range(1,6):

        Accuracy=CheckAccuracy(X,Y,K)

        print("Accuracy with K=",K,"is:",Accuracy*100,"%")

def main():

    Datapath="MarvellousInfosystems_PlayPredictor.csv"

    PlayPredictor(Datapath)

if __name__=="__main__":
    main()