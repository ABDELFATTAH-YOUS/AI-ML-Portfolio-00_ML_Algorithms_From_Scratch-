import numpy as np

class knn:
    def __init__(self, data, k):
        self.data = data
        self.k = k
        
    def calculate_distance(self, new_point):
        distances = []

        x = new_point.values  

        for j in range(len(self.data)):
            y = self.data.iloc[j, :-1].values  
            label = self.data.iloc[j, -1]      
            
            temp = 0
            for s, h in zip(x, y):
                temp += (s - h) ** 2
            
            dist = np.sqrt(temp)
            distances.append((dist, label))

        distances.sort(key=lambda x: x[0])
        return distances[:self.k]
    
    def clasification(self, new_data):
        predicted_results = []

        for i in range(len(new_data)):
            pro = self.calculate_distance(new_data.iloc[i])

            cls = {}
            for neighbor in pro:
                c = int(neighbor[1])
                cls[c] = cls.get(c, 0) + 1

            predicted_class = max(cls, key=cls.get)
            predicted_results.append(predicted_class)

        return predicted_results