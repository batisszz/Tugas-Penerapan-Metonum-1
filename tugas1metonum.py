import numpy as np
import matplotlib.pyplot as plt
# 1. Dataset (Contoh: x=Jam Belajar, y=Nilai Ujian)
x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([45, 50, 55, 60, 68, 70, 80, 85, 92, 95])

# 2. Menghitung jumlah data (n) dan rata-rata
n = np.size(x)
mean_x = np.mean(x)
mean_y = np.mean(y)

# 3. Menghitung Cross-deviation dan Sum-squared deviation
SS_xy = np.sum(y*x) - n*mean_y*mean_x
SS_xx = np.sum(x*x) - n*mean_x*mean_x

# 4. Menghitung koefisien b (slope) dan a (intercept)
b = SS_xy / SS_xx
a = mean_y - b*mean_x

# 5. Menampilkan hasil perhitungan ke layar
print(f"Hasil Perhitungan:")
print(f"Intercept (a) : {a:.2f}")
print(f"Slope (b)     : {b:.2f}")
print(f"Persamaan     : y = {a:.2f} + {b:.2f}x")

# 6. Plotting Grafik
plt.scatter(x, y, color = "blue", label = "Data Asli")
y_pred = a + b*x
plt.plot(x, y_pred, color = "red", label = "Garis Regresi")
plt.xlabel('Jam Belajar')
plt.ylabel('Nilai Ujian')
plt.legend()
plt.title('Penerapan Regresi Linear')
plt.show()
