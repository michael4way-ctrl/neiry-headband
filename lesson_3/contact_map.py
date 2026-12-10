import math
import tkinter as tk


CONTACT_COLORS = {
    "Хороший": "#168362",
    "Слабый": "#bb860c",
    "Плохой": "#c34739",
    "Нет данных": "#89949a",
}


def describe_contact(kohm):
    if kohm is None or math.isnan(kohm) or kohm < 0:
        return "Нет данных", "—"
    if math.isinf(kohm):
        return "Плохой", "∞"
    if kohm < 1000:
        state = "Хороший"
    elif kohm < 2000:
        state = "Слабый"
    else:
        state = "Плохой"
    return state, f"{kohm:.0f} кОм"


class ContactMap(tk.Canvas):
    def __init__(self, parent):
        super().__init__(parent, width=260, height=205, bg="white",
                         highlightthickness=1, highlightbackground="#d2dfd8")
        self.values = {}
        self.bind("<Configure>", lambda _: self.draw())

    def update_values(self, values):
        if self.values != values:
            self.values = values
            self.draw()

    def draw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        if width < 100 or height < 80:
            return
        x = width / 2
        y = (height - 24) / 2
        r = min(58, width * 0.22, (height - 62) / 2.4)
        edge, ink = "#859992", "#273d36"
        self.create_text(x, y-r-17, text="НОС ↑", fill="#526660", font=("Helvetica", 9))
        for side in (-1, 1):
            ear = x + side * r * 0.93
            self.create_oval(ear-6, y-13, ear+6, y+13, outline=edge, fill="#eaf1ed")
        self.create_oval(x-r, y-r, x+r, y+r*1.1, fill="#eff5f1", outline=edge, width=1.5)
        self.create_polygon(x-7, y-r+2, x, y-r-7, x+7, y-r+2,
                            fill="#eff5f1", outline=edge)
        for name, side, back in (("T3", -1, False), ("T4", 1, False),
                                 ("O1", -1, True), ("O2", 1, True)):
            px = x + side * r * (0.46 if back else 0.92)
            py = y + r * (0.84 if back else 0.05)
            tx = x + side * (width / 2 - 12)
            ty = py + (15 if back else -19)
            anchor = "w" if side < 0 else "e"
            state, value = describe_contact(self.values.get(name))
            color = CONTACT_COLORS[state]
            self.create_line(px, py, x + side*(r+4), ty, tx-side*32, ty, fill=edge)
            self.create_oval(px-6, py-6, px+6, py+6, fill=color, outline="white", width=2)
            self.create_text(tx, ty-7, text=name, anchor=anchor, fill=ink,
                             font=("Helvetica", 11, "bold"))
            self.create_text(tx, ty+8, text=value, anchor=anchor, fill=ink,
                             font=("Helvetica", 10))
        for i, state in enumerate(("Хороший", "Слабый", "Плохой")):
            cx, cy = 10 + i * (width-12)/3, height-14
            self.create_oval(cx, cy-4, cx+8, cy+4, fill=CONTACT_COLORS[state], outline="")
            self.create_text(cx+12, cy, text=state, anchor="w", fill=ink, font=("Helvetica", 10))
