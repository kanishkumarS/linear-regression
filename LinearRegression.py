import matplotlib.pyplot as mlp

class LinearRegression:

    def __init__(self, data_X : list[float], data_Y : list[float], labelX : str = "X axis" , labelY : str = "Y axis") -> None:

        self.data_X = data_X.copy()
        self.data_Y = data_Y.copy()
        self.length = len(data_X)
        self.label_X = labelX
        self.label_Y = labelY

        if len(data_Y) != self.length:
            raise ValueError("X and Y must have Equal Length")
        if self.length < 2:
            raise ValueError("More data Needed")

        self.Slope, self.Intercept = self._fit()

        self.R_Line, self.LastValue = list(), 0
        for x in self.data_X:
            self.R_Line.append(self.Slope*x+ self.Intercept)
            self.LastValue = max(self.LastValue, x)

    def _fit(self) -> tuple[float,float]:
        sum_x, sum_y, sum_sq_x, sum_xy =  0, 0, 0, 0
        for x_now, y_now in zip(self.data_X, self.data_Y):

            sum_x += x_now
            sum_y += y_now
            sum_sq_x += x_now**2
            sum_xy += x_now*y_now

        delta = (self.length*sum_sq_x - sum_x**2)
        deltaM = (self.length*sum_xy-sum_x*sum_y)
        deltaC = (sum_sq_x*sum_y - sum_x*sum_xy)

        if delta == 0:
            raise ValueError("No fit Line determined due Identical Value of X")
        return deltaM/delta, deltaC/delta
        
        
    def show_Graph(self, toPredict = None ) -> None:
        Plot_X, Plot_Y, Plot_P = self.data_X.copy(), self.data_Y.copy(), self.R_Line.copy()

        mlp.xlabel(self.label_X)
        mlp.ylabel(self.label_Y)
        mlp.scatter(Plot_X, Plot_Y)

        if toPredict is not None:
            for xp in range(self.LastValue+1, int(toPredict)+1):
                predicted_value = self.Predict(xp)
                Plot_X.append(xp)
                Plot_Y.append(predicted_value)
                Plot_P.append(predicted_value)
        
        mlp.plot(Plot_X, Plot_P, linewidth = 1, linestyle = "--", color = "red", marker = "*")
        mlp.show()

    def Predict(self, N : float) -> float:
        return self.Slope*N+self.Intercept
    
    def get_equation(self) -> str:
        return f"Y(X) = {self.Slope : .4f}X + {self.Intercept : .4f}"
    
    def CalculateMAE(self) -> float:
        error = 0
        for x, y in zip(self.data_X, self.data_Y):
            error += abs(y-self.Predict(x))
        return error/self.length
        
X = [1, 2, 3, 4, 5]
Y = [18, 27, 41, 52, 61]

model = LinearRegression(
    X,
    Y,
    "Hours Studied",
    "Marks"
)

print("Equation :", model.get_equation())
print("Error    :", model.CalculateMAE())
print("Predict  :", model.Predict(8))

model.show_Graph(8)


