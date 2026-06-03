import pandas as pd
from visualization import (actual_vs_predicted,correlation_heatmap)
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error
df=pd.read_csv("data.csv")
X=df.drop("NextScore",axis=1)
y=df["NextScore"]
X_train, X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=LinearRegression()
model.fit(X_train,y_train)
predictions=model.predict(X_test)

r2=r2_score(y_test,predictions)
print("R2 Score:",r2)

mae=mean_absolute_error(y_test,predictions)
print("MAE:",mae)

#user input to be predicted
study_hours = float(input("Enter Study Hours: "))
quiz_avg = float(input("Enter Quiz Average: "))
if not (0 <= quiz_avg <= 100):
    print("Quiz Average must be between 0 and 100")
    exit()
attendance = float(input("Enter Attendance %: "))
if not (0 <= attendance <= 100):
    print("Attendance must be between 0 and 100")
    exit()

chapters = float(input("Enter Chapters Completed: "))
revisions = float(input("Enter Revisions: "))
if not (0 <= revisions <= 10):
    print("Revisions must be between 0 and 10")
    exit()
assignments = float(input("Enter Assignments Completed: "))

user_data = pd.DataFrame({
    "StudyHours": [study_hours],
    "QuizAvg": [quiz_avg],
    "Attendance": [attendance],
    "Chapters": [chapters],
    "Revisions": [revisions],
    "Assignments": [assignments]
})

prediction = model.predict(user_data)
score = prediction[0]
score = max(0, min(score, 100))
print()
print(f"Predicted Next Score: {score:.2f}")

actual_vs_predicted(y_test,predictions)
correlation_heatmap(df)
