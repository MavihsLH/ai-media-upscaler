import matplotlib.pyplot as plt
import numpy as np

# Define the models and their metrics
models = ['ESPCN', 'FSRCNN', 'LAPSRN', 'Real-ESRGAN', 'EDSR']
lpips = [0.2783336907997727, 0.2791076784208417, 0.2795198585093021, 0.15008307341486216, 0.024446528255939484]
psnr = [45.75362994179048, 43.42051002805721, 45.55247785621575, 31.330868803848265, 39.205289395956896]
ssim = [0.9989, 0.9985, 0.9928, 0.8139, 0.9968]
brisque = [65.85219474304117, 63.288767631547074, 37.09810589299313, 21.97159930803878, 35.06416191402565]

# Create the first plot for PSNR and BRISQUE score together
x = np.arange(len(models))  # model index positions
width = 0.35  # bar width

fig, ax = plt.subplots(figsize=(8, 6))

ax.bar(x - width/2, psnr, width, label='PSNR', color='lightgreen')
ax.bar(x + width/2, brisque, width, label='BRISQUE', color='lightgoldenrodyellow')
ax.set_title('PSNR & BRISQUE')
ax.set_ylabel('Score')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()

plt.tight_layout()
plt.show()  # Display the first plot

# Now, create the second plot for LPIPS loss and SSIM together
fig, ax = plt.subplots(figsize=(8, 6))

ax.bar(x - width/2, lpips, width, label='LPIPS', color='lightcoral')
ax.bar(x + width/2, ssim, width, label='SSIM', color='lightskyblue')
ax.set_title('LPIPS vs SSIM')
ax.set_ylabel('Score')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()

plt.tight_layout()
plt.show()  # Display the second plot
