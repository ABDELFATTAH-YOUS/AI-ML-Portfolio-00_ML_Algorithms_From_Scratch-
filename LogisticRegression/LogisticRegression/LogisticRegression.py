import numpy as np 
import pandas as pd
import random

class logisticRegression():
    def __init__(self):
        self.wights=None
        self.base=None
        
    def sigmoid(self,z):
        return 1/(1+np.exp(-z))
    def train(self,x,y,lr=0.01,threadshot=0.5,epchs=100,lambda_=0.01,show_steps=False):
        if (x.shape[0]!=y.shape[0]):
            print("data is not suitabel :( )")
        # Initializes random weights (w) and bias (b)
        m=x.shape[1]
        n=x.shape[0]
        self.wights=np.random.randn(m)
        self.base=random.random()
        # Computes the linear combination: z = w·x + b
        for epch in range(epchs):
            cost=[]
           
            TP=TN=FP=FN=0
            gra=np.zeros(m)
            errors=[]
            for i in range(n):
                featurs=x.iloc[i].values
                z=self.wights @ featurs + self.base
                pre_y=self.sigmoid(z)
                if pre_y >= threadshot:
                    cls=1
                else:
                    cls=0
                    
                if y[i] == 1:
                    if cls == 1:
                        TP += 1
                    else:
                        FN += 1
                else:
                    if cls == 1:
                        FP += 1
                    else:
                        TN += 1    
                
                eps = 1e-9
                loss = -y[i]*np.log(pre_y + eps) - (1-y[i])*np.log(1-pre_y + eps)

                gra += (pre_y - y[i]) * featurs + lambda_ * self.wights
                errors.append( pre_y- y[i] )
                cost.append(loss)
            # Update Parameters
            errors = np.array(errors)
            dw = (1/n) * gra
            db = (1/n) * errors.sum()
            self.wights-=lr*dw
            self.base-=lr*db
            cost=np.array(cost)
            Acc = (TP + TN) / (TP + TN + FP + FN + 1e-9)
            Precision = TP / (TP + FP + 1e-9)
            Recall = TP / (TP + FN + 1e-9)
            F1 = 2 * (Precision * Recall) / (Precision + Recall + 1e-9)
            if show_steps:
                print(f"epch {epch} loss {cost.mean():.4f} : Acc={Acc:.4f} F1={F1:.4f}  Precision={Precision:.4f} Recall={Recall:.4f}")
            
            
    def val(self,x,y,threadshot=0.5):
        if (x.shape[0]!=y.shape[0]):
            print("data is not suitabel :( )")
        n=x.shape[0]
     
        TP=TN=FP=FN=0
            
        
        for i in range(n):
                featurs=x.iloc[i].values
                z=self.wights @ featurs + self.base
                pre_y=self.sigmoid(z)
                if pre_y >= threadshot:
                    cls=1
                else:
                    cls=0
                    
                if y[i] == 1:
                    if cls == 1:
                        TP += 1
                    else:
                        FN += 1
                else:
                    if cls == 1:
                        FP += 1
                    else:
                        TN += 1    
                
               
    
        Acc = (TP + TN) / (TP + TN + FP + FN + 1e-9)
        Precision = TP / (TP + FP + 1e-9)
        Recall = TP / (TP + FN + 1e-9)
        F1 = 2 * (Precision * Recall) / (Precision + Recall + 1e-9)
        print(f"Acc : {Acc:.4f} F1 : {F1:.4f}  Precision : {Precision:.4f} Recall : {Recall:.4f}")
            
    def predict(self,x,threadshot=0.5):
        
        n=x.shape[0]
        results=[]
        for i in range(n):
                featurs=x.iloc[i].values
                z=self.wights @ featurs + self.base
                pre_y=self.sigmoid(z)
                if pre_y >= threadshot:
                    cls=1
                else:
                    cls=0
                results.append(cls)
                
        return results
                
        
                
                
        