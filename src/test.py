from tkinter import Tk, ttk
import os, ctypes

if os.name == "nt":
    ctypes.windll.shcore.SetProcessDpiAwareness(1)

root = Tk()
text = ttk.Label(root, text="Everything is Fine!")
text.pack(padx=25, pady=30)

root.mainloop()