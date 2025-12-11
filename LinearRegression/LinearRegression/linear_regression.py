import numpy as np
import random 
class linearRegration():
    def __init__(self):
        
        self.weight=None
        self.base=0
        

    def train(self, x_features, target, epochs=1000, lr=0.001):
        if x_features.shape[0] != target.shape[0]:
            print("data have not the same size :)")
            return
        
        n = x_features.shape[0]
        m = x_features.shape[1]

        self.weight = np.random.randn(m)
        self.base   = random.random()
    
        for epoch in range(epochs):
            errors = []
            gra = np.zeros(m)   

            for i in range(n):
                xi = x_features.iloc[i].values   
                y_pred = xi @ self.weight + self.base

                error = y_pred - target[i]
                
                errors.append(error)

                gra += error * xi   

            errors = np.array(errors)
            mse = (errors**2).mean()
         
            mae = np.mean(np.abs(errors))
  
            dw = (1/n) * gra
            db = (1/n) * errors.sum()

            self.weight -= lr * dw
            self.base   -= lr * db

            if epoch % 500 == 0:
                print(f"Epoch {epoch} | MSE = {mse} | RMSE = {np.sqrt(mse)} | MAE = {mae}")
                
        return self.weight,self.base

            
    def predict(self,x_features):
        try:
            n = x_features.shape[0]
            results=[]
            for i in range(n):
                xi = x_features.iloc[i].values   
                y_pred = xi @ self.weight + self.base
                results.append(y_pred)
            return results
        except:
            print("your data is not suitabel :( ")
            
    def minmax_scale(self, df):
        self.min_vals = df.min()
        self.max_vals = df.max()
        return (df - self.min_vals) / (self.max_vals - self.min_vals + 1e-9)


    def val(self, x_features, target):
        if x_features.shape[0] != target.shape[0]:
            print("data have not the same size :)")
            return
        n = x_features.shape[0]
        
        errors = []
        
        for i in range(n):
                xi = x_features.iloc[i].values   
                y_pred = xi @ self.weight + self.base

                error = y_pred - target[i]
                errors.append(error)
        
        errors = np.array(errors)
        mae = np.mean(np.abs(errors))
        mse = (errors**2).mean()
        print(f" MSE = {mse} | RMSE = {np.sqrt(mse)} | MAE = {mae}")








