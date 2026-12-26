"""Draw the KNP spikes for one hit and one false alarm using only NumPy and SVG."""
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
data=np.load(root/'cal10_s0/test.npz')
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="840" viewBox="0 0 1160 840">',
     '<rect width="1160" height="840" fill="#f4f6fa"/>',
     '<g font-family="DejaVu Sans, sans-serif" fill="#142844">']
def text(x,y,value,size=15,color='#142844',bold=False,anchor='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{value}</text>')
text(45,53,'Как 50 нейронов выбирают класс нагрева',30,bold=True)
text(46,84,'KNP CPU  ·  10 тактов  ·  seed 0  ·  исходные веса, пороги подобраны на cal',17,'#415570')
palette=['#62708a','#3676a9','#188771','#b66900','#713faf']
for side,(idx,title,color) in enumerate([(457,'Верное обнаружение','#087261'),(372,'Ложная тревога','#ba452d')]):
    x=40+side*550
    svg.append(f'<rect x="{x}" y="112" width="530" height="638" rx="17" fill="white" stroke="#d0dae7"/>')
    text(x+22,151,title,22,color,True)
    text(x+22,181,f'Окно {idx}   ·   Факт {data["labels"][idx]}   ·   Прогноз 4',16)
    text(x+22,222,'Класс',13,'#516582')
    text(x+473,222,'Сумма',13,'#516582',anchor='middle')
    for k in range(10):
        text(x+98+k*36,222,str(k+1),13,'#516582',anchor='middle')
    spikes=data['spikes'][idx].reshape(10,5,10)
    for c in range(5):
        y=238+c*92
        svg.append(f'<rect x="{x+13}" y="{y}" width="504" height="84" rx="7" fill="{palette[c]}" opacity="{0.10 if c==4 else 0.045}"/>')
        text(x+40,y+49,str(c),21,palette[c],True,'middle')
        text(x+473,y+49,str(int(spikes[:,c].sum())),21,palette[c],True,'middle')
        for k in range(10):
            for j in range(10):
                active=spikes[k,c,j]
                fill=palette[c] if active else '#dce3ed'
                svg.append(f'<circle cx="{x+98+k*36}" cy="{y+10+j*7.1:.1f}" r="{3.3 if active else 1.5}" fill="{fill}"/>')
    text(x+265,726,'Такты предъявления окна',14,'#516582',anchor='middle')
text(44,788,'Каждая строка точек — один нейрон. Цветная точка — спайк. Серые точки — отсутствие спайка.',16)
text(44,817,'В обоих окнах у класса 4 восемь голосов. Слева ΔT ≥ 6 °C, справа ΔT &lt; 0,5 °C.',16)
svg.append('</g></svg>')
(root/'spikes.svg').write_text('\n'.join(svg))
